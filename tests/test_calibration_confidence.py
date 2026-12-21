"""Calibração e confiança (v2.15): split seguro, ECE/Brier, cobertura-risco,
incerteza em amostras pequenas, proveniência e audit log de perfis.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from nios.calibration import (
    GuidedCalibrationProtocol,
    load_subject_profile,
    save_subject_profile,
)
from nios.confidence import (
    evaluate_calibrator,
    fit_calibrator,
    risk_coverage_curve,
)
from nios.neural_api import NeuralAPI, NeuralAPIConfig
from nios.security.audit_chain import TamperEvidentAuditLog


def _api() -> NeuralAPI:
    return NeuralAPI(
        NeuralAPIConfig(
            model_path="missing.joblib",
            onnx_model_path="missing_v2.onnx",
            onnx_model_path_v2="missing_v2.onnx",
            channel_indices=(0, 1),
            channel_quality_weighter=False,
        )
    )


def _calibrated_api() -> NeuralAPI:
    rng = np.random.default_rng(0)
    protocol = GuidedCalibrationProtocol(trials_per_class=2, seed=3)
    while not protocol.is_complete:
        label = protocol.current_label
        offset = 0.0 if label == "left_hand" else 0.5
        window = rng.normal(scale=1.0, size=(2, 100)) + offset * np.sin(
            np.linspace(0.0, 20.0, 100)
        )
        protocol.add_trial(window)
    api = _api()
    from nios.calibration import calibrate_from_protocol

    assert calibrate_from_protocol(api, protocol).success is True
    return api


def test_fit_calibrator_only_on_calibration_or_validation_split() -> None:
    conf = np.asarray([0.95, 0.9, 0.95, 0.85, 0.9, 0.95])
    correct = np.asarray([True, True, False, True, False, True])
    calibrator = fit_calibrator(conf, correct, split="calibration")
    assert calibrator.fit_split == "calibration"
    assert calibrator.fit_n == conf.size
    assert calibrator.temperature > 1.0
    assert calibrator.ece_before >= 0.0
    assert calibrator.ece_after >= 0.0
    assert 0.0 <= calibrator.threshold <= 1.0
    payload = calibrator.to_dict()
    assert payload["fit_split"] == "calibration"
    assert "test" not in payload["fit_split"]

    validation = fit_calibrator(conf, correct, split="validation")
    assert validation.fit_split == "validation"

    with pytest.raises(ValueError, match="calibration/validation"):
        fit_calibrator(conf, correct, split="test")
    with pytest.raises(ValueError, match="calibration/validation"):
        fit_calibrator(conf, correct, split="evaluation")


def test_evaluate_calibrator_reports_provenance_metrics_and_uncertainty() -> None:
    fit_conf = np.asarray([0.95, 0.9, 0.95, 0.85, 0.9, 0.95, 0.8, 0.7])
    fit_correct = np.asarray([True, True, False, True, False, True, True, False])
    calibrator = fit_calibrator(fit_conf, fit_correct, split="calibration")

    test_conf = np.asarray([0.92, 0.86, 0.61, 0.55, 0.42, 0.31])
    test_correct = np.asarray([True, False, True, True, False, False])
    report = evaluate_calibrator(
        calibrator,
        test_conf,
        test_correct,
        dataset="synthetic_demo",
        cohort="healthy_adults",
        subject_ids=["s1", "s1", "s1", "s2", "s2", "s2"],
    )
    assert report["dataset"] == "synthetic_demo"
    assert report["cohort"] == "healthy_adults"
    assert report["n"] == 6
    assert report["split"] == "evaluation"
    assert report["calibrator"]["fit_split"] == "calibration"
    assert report["calibrator"]["fit_n"] == 8
    assert report["calibrator"]["temperature"] == pytest.approx(calibrator.temperature)
    assert 0.0 <= report["ece"] <= 1.0
    assert 0.0 <= report["ece_before"] <= 1.0
    assert 0.0 <= report["brier"] <= 1.0
    assert 0.0 <= report["brier_before"] <= 1.0
    assert report["accuracy"] == pytest.approx(3 / 6)
    assert report["small_sample"] is True
    assert "warning" in report
    uncertainty = report["uncertainty"]
    low, high = uncertainty["accuracy_wilson_95ci"]
    assert 0.0 <= low <= report["accuracy"] <= high <= 1.0
    assert len(uncertainty["ece_bootstrap_95ci"]) == 2
    assert len(uncertainty["brier_bootstrap_95ci"]) == 2
    assert len(report["risk_coverage"]) >= 2
    assert report["reliability"]
    assert set(report["per_subject"]) == {"s1", "s2"}
    for subject, row in report["per_subject"].items():
        assert row["dataset"] == "synthetic_demo"
        assert row["cohort"] == "healthy_adults"
        assert row["n"] == 3
        assert row["small_sample"] is True
        assert "accuracy_wilson_95ci" in row
        assert subject in {"s1", "s2"}

    # O calibrador não muda ao avaliar outro conjunto (não há fit no teste).
    other = evaluate_calibrator(
        calibrator,
        np.asarray([0.99, 0.01]),
        np.asarray([False, True]),
        dataset="synthetic_demo",
        cohort="healthy_adults",
    )
    assert calibrator.temperature == fit_calibrator(
        fit_conf, fit_correct, split="calibration"
    ).temperature
    assert other["n"] == 2
    assert other["small_sample"] is True


def test_evaluate_calibrator_requires_dataset_cohort_and_valid_subject_ids() -> None:
    calibrator = fit_calibrator(
        [0.9, 0.8, 0.7, 0.6], [True, True, False, False], split="validation"
    )
    with pytest.raises(ValueError, match="dataset"):
        evaluate_calibrator(calibrator, [0.9], [True], dataset="", cohort="x")
    with pytest.raises(ValueError, match="cohort"):
        evaluate_calibrator(calibrator, [0.9], [True], dataset="d", cohort=" ")
    with pytest.raises(ValueError, match="subject_ids"):
        evaluate_calibrator(
            calibrator,
            [0.9, 0.8],
            [True, False],
            dataset="d",
            cohort="c",
            subject_ids=["only-one"],
        )


def test_risk_coverage_curve_is_monotonic_and_exact() -> None:
    conf = np.asarray([0.95, 0.85, 0.75, 0.25])
    correct = np.asarray([True, True, False, False])
    rows = risk_coverage_curve(conf, correct)
    assert rows[0]["threshold"] == 0.0
    assert rows[0]["coverage"] == 1.0
    assert rows[0]["risk"] == pytest.approx(0.5)
    assert rows[-1]["threshold"] == 1.0
    assert rows[-1]["accepted"] == 0
    assert rows[-1]["coverage"] == 0.0
    thresholds = [row["threshold"] for row in rows]
    assert thresholds == sorted(thresholds)
    coverages = [row["coverage"] for row in rows]
    assert coverages == sorted(coverages, reverse=True)
    middle = next(row for row in rows if row["threshold"] == 0.75)
    assert middle["accepted"] == 3
    assert middle["risk"] == pytest.approx(1 / 3)
    assert 0.0 <= middle["risk_ci_low"] <= middle["risk"] <= middle["risk_ci_high"] <= 1.0
    with pytest.raises(ValueError, match="empty"):
        risk_coverage_curve([], [])


def test_guided_protocol_keeps_trial_by_trial_history() -> None:
    protocol = GuidedCalibrationProtocol(trials_per_class=1, seed=7)
    label = protocol.current_label
    assert protocol.history() == []
    assert protocol.add_trial(np.ones((2, 8)), accepted=False) is False
    assert protocol.add_trial(np.ones((2, 8))) is True
    assert protocol.add_trial(np.ones((2, 8)), accepted=False) is False
    assert protocol.add_trial(np.ones((2, 8))) is True
    history = protocol.history()
    assert len(history) == 4
    assert [row["accepted"] for row in history] == [False, True, False, True]
    assert [row["label"] for row in history] == [label, label, "right_hand" if label != "right_hand" else "left_hand", "right_hand" if label != "right_hand" else "left_hand"]
    assert history[1]["shape"] == [2, 8]
    assert history[1]["collected_index"] == 0
    assert history[3]["collected_index"] == 1
    assert protocol.summary()["history"] == 4
    protocol.reset()
    assert protocol.history() == []


def test_subject_profile_save_and_load_are_audited(tmp_path: Path) -> None:
    api = _calibrated_api()
    audit = TamperEvidentAuditLog()
    plain = tmp_path / "subject.joblib"
    assert (
        save_subject_profile(
            api,
            plain,
            audit_log=audit,
            actor="operator-1",
            metadata={"subject": "s1", "dataset": "bnci", "cohort": "stroke"},
        )
        is True
    )
    sealed = tmp_path / "subject.enc"
    assert (
        save_subject_profile(
            api,
            sealed,
            password="segredo-forte",
            audit_log=audit,
            actor="operator-1",
        )
        is True
    )
    loaded = load_subject_profile(
        _api(), plain, audit_log=audit, actor="operator-1"
    )
    assert loaded.success is True
    failed = load_subject_profile(
        _api(), sealed, password="errada", audit_log=audit, actor="operator-1"
    )
    assert failed.success is False
    assert load_subject_profile(
        _api(), sealed, password="segredo-forte", audit_log=audit, actor="operator-1"
    ).success is True

    entries = [entry for entry in audit.entries if entry.event_type == "subject_profile"]
    assert len(entries) == 5
    assert [entry.payload["action"] for entry in entries] == [
        "save",
        "save",
        "load",
        "load",
        "load",
    ]
    assert [entry.payload["success"] for entry in entries] == [
        True,
        True,
        True,
        False,
        True,
    ]
    assert entries[0].payload["encrypted"] is False
    assert entries[1].payload["encrypted"] is True
    assert entries[0].payload["path"] == "subject.joblib"
    assert entries[0].actor == "operator-1"
    assert all("segredo-forte" not in str(entry.payload) for entry in audit.entries)
    assert audit.verify_chain().valid


def test_ea_reference_save_and_load_are_audited(tmp_path: Path) -> None:
    api = _api()
    api._calibrated_ea_reference = np.eye(2)
    api._calibrated_ea_whitener = np.eye(2)
    api._ea_reference_count = 4
    audit = TamperEvidentAuditLog()
    plain = tmp_path / "ea.joblib"
    sealed = tmp_path / "ea.enc"
    assert api.save_ea_reference(plain, metadata={"subject": "s1"}, audit_log=audit) is True
    assert api.save_ea_reference(
        sealed, password="senha-forte", audit_log=audit, actor="operator-2"
    ) is True
    assert _api().load_ea_reference(plain, audit_log=audit) is True
    assert _api().load_ea_reference(
        sealed, password="errada", audit_log=audit
    ) is False
    assert _api().load_ea_reference(
        sealed, password="senha-forte", audit_log=audit
    ) is True

    entries = [entry for entry in audit.entries if entry.event_type == "ea_profile"]
    assert len(entries) == 5
    assert [entry.payload["action"] for entry in entries] == [
        "save",
        "save",
        "load",
        "load",
        "load",
    ]
    assert [entry.payload["success"] for entry in entries] == [
        True,
        True,
        True,
        False,
        True,
    ]
    assert entries[0].payload["encrypted"] is False
    assert entries[1].payload["encrypted"] is True
    assert entries[1].actor == "operator-2"
    assert all("senha-forte" not in str(entry.payload) for entry in audit.entries)
    assert audit.verify_chain().valid


def test_failed_ea_save_without_reference_is_audited(tmp_path: Path) -> None:
    audit = TamperEvidentAuditLog()
    assert _api().save_ea_reference(tmp_path / "none.joblib", audit_log=audit) is False
    entries = list(audit.entries)
    assert len(entries) == 1
    assert entries[0].event_type == "ea_profile"
    assert entries[0].payload["success"] is False
    assert audit.verify_chain().valid


@pytest.mark.parametrize(
    "kwargs",
    [
        {"dataset": "", "cohort": "c"},
        {"dataset": "d", "cohort": ""},
    ],
)
def test_evaluate_calibrator_validates_required_context(kwargs: dict[str, Any]) -> None:
    calibrator = fit_calibrator([0.8, 0.2], [True, False], split="calibration")
    values: dict[str, Any] = {
        "confidences": [0.8],
        "correct": [True],
        "dataset": "d",
        "cohort": "c",
    }
    with pytest.raises(ValueError):
        evaluate_calibrator(
            calibrator,
            values["confidences"],
            values["correct"],
            dataset=str(kwargs["dataset"]),
            cohort=str(kwargs["cohort"]),
        )
