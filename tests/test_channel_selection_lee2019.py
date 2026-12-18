"""Testes do seletor de canais do Lee2019_MI (greedy forward, kappa cross-session).

Usam covariâncias sintéticas (sem MOABB nem rede). O avaliador e o greedy são
os mesmos do script real; o ``main`` é coberto com o carregador substituído.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
CHANNELS = ["C0", "C1", "C2", "C3"]


def _load_script() -> Any:
    spec = importlib.util.spec_from_file_location(
        "select_channels_lee2019",
        ROOT / "scripts" / "select_channels_lee2019.py",
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _synthetic_record(
    seed: int = 5,
    per_class: int = 60,
    samples: int = 128,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    channels = len(CHANNELS)
    class_covs = {
        0: np.diag([5.0, 1.0, 1.0, 1.0]),
        1: np.diag([1.0, 5.0, 1.0, 1.0]),
    }
    session_gain = {
        "1": np.diag([1.0, 1.0, 1.0, 1.0]),
        "2": np.diag([1.15, 0.9, 1.0, 1.0]),
    }
    covs: list[np.ndarray] = []
    labels: list[int] = []
    sessions: list[str] = []
    for session in ("1", "2"):
        gain = session_gain[session]
        for cls in (0, 1):
            cov = gain @ class_covs[cls] @ gain
            for _ in range(per_class):
                signal = rng.multivariate_normal(
                    np.zeros(channels), cov, size=samples
                ).T
                centered = signal - signal.mean(axis=1, keepdims=True)
                trial_cov = centered @ centered.T / (samples - 1)
                covs.append(trial_cov)
                labels.append(cls)
                sessions.append(session)
    return {
        "covs": np.asarray(covs, dtype=float),
        "labels": np.asarray(labels, dtype=np.int64),
        "sessions": np.asarray(sessions),
        "channel_names": list(CHANNELS),
        "session_labels": ["1", "2"],
        "sampling_rate": 250.0,
        "window_seconds": float(samples / 250.0),
    }


def test_session_evaluator_separates_signal_channels() -> None:
    module = _load_script()
    record = _synthetic_record()
    evaluator = module.SessionSubsetEvaluator(
        [record["covs"]], [record["labels"]], [record["sessions"]], CHANNELS
    )
    signal_subset = evaluator.evaluate(("C0", "C1"), [1])
    noise_subset = evaluator.evaluate(("C2", "C3"), [1])
    assert signal_subset["kappa"] > 0.5  # noqa: PLR2004
    assert signal_subset["accuracy"] > 0.7  # noqa: PLR2004
    assert noise_subset["kappa"] < signal_subset["kappa"]
    assert set(signal_subset["per_subject"]) == {"1"}
    with pytest.raises(ValueError, match="two sessions"):
        module.SessionSubsetEvaluator(
            [record["covs"]],
            [record["labels"]],
            [np.full(len(record["labels"]), "only")],
            CHANNELS,
        )


def test_greedy_forward_uses_pair_seed_and_improves_kappa() -> None:
    module = _load_script()
    record = _synthetic_record()
    evaluator = module.SessionSubsetEvaluator(
        [record["covs"]], [record["labels"]], [record["sessions"]], CHANNELS
    )
    greedy = module.greedy_forward_kappa(
        evaluator,
        CHANNELS,
        target_size=3,
        select_subjects=[1],
        eval_subjects=[1],
    )
    assert greedy["pair_seed"] == ["C0", "C1"]
    assert greedy["selected_channels"][:2] == ["C0", "C1"]
    assert len(greedy["selected_channels"]) == 3  # noqa: PLR2004
    assert [entry["step"] for entry in greedy["history"]] == [2, 3]
    assert greedy["history"][0]["kappa_select"] > 0.5  # noqa: PLR2004
    with pytest.raises(ValueError, match="at least 2"):
        module.greedy_forward_kappa(
            evaluator,
            CHANNELS,
            target_size=1,
            select_subjects=[1],
            eval_subjects=[1],
        )


def test_kappa_handles_single_class_truth() -> None:
    module = _load_script()
    truth = np.zeros(4, dtype=np.int64)
    pred = np.asarray([0, 0, 0, 1], dtype=np.int64)
    assert module._kappa(truth, pred) == pytest.approx(0.75)
    assert module._kappa(np.asarray([], dtype=np.int64), pred[:0]) == 0.0


def test_select_channels_lee2019_main_writes_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    module = _load_script()
    record = _synthetic_record()
    monkeypatch.setattr(
        module, "_load_subject_covs", lambda subject, **kwargs: record
    )
    out = tmp_path / "channel_selection_lee2019.json"
    code = module.main(
        [
            "--subjects",
            "1",
            "2",
            "3",
            "4",
            "--select-subjects",
            "1",
            "2",
            "--eval-subjects",
            "3",
            "4",
            "--target-size",
            "2",
            "--default-channels",
            "C0",
            "C2",
            "C3",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    payload = json.loads(out.read_text(encoding="utf-8"))
    assert payload["n_channels_candidates"] == len(CHANNELS)
    assert payload["selected_channels"] == ["C0", "C1"]
    assert payload["default_channels"] == ["C0", "C2", "C3"]
    assert "gain_kappa_eval" in payload
    assert set(payload["selected_eval"]["per_subject"]) == {"3", "4"}


def test_select_channels_lee2019_rejects_bad_arguments(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    module = _load_script()
    assert module.main(["--target-size", "1"]) == 2  # noqa: PLR2004
    assert module.main(["--subjects", "1", "--select-subjects", "9"]) == 2  # noqa: PLR2004
    assert "-ERROR-" in capsys.readouterr().out
