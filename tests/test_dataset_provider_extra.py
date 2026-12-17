"""Cobertura dos caminhos de carregamento (wfdb, MNE, MOABB) com módulos falsos."""

from __future__ import annotations

import importlib.machinery
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from typing import Any, ClassVar

import numpy as np
import pandas as pd
import pytest

from nios.data import neural_dataset_provider as provider_module
from nios.data.neural_dataset_provider import NeuralDatasetProvider

SAMPLING_RATE = 160.0
N_CHANNELS = 2
N_SAMPLES = 40
N_EPOCHS = 3
EPOCH_SAMPLES = 20


class _FakeEpochs:
    info: ClassVar[dict[str, float]] = {"sfreq": SAMPLING_RATE}
    ch_names: ClassVar[list[str]] = ["C3", "C4"]

    def __init__(self) -> None:
        self._data = np.random.default_rng(0).normal(
            size=(N_EPOCHS, N_CHANNELS, EPOCH_SAMPLES)
        )

    def get_data(self, copy: bool = False) -> np.ndarray:
        return self._data


class _FakeParadigm:
    channels: ClassVar[list[str] | None] = None

    def get_data(
        self, dataset: Any, subjects: list[int], return_epochs: bool
    ) -> tuple[Any, Any, Any]:
        labels = np.array(["left_hand", "right_hand", "left_hand"])
        metadata = pd.DataFrame(
            {
                "run": ["0", "1", "2"],
                "session": ["0train", "1test", "0train"],
            }
        )
        return _FakeEpochs(), labels, metadata


def _module(name: str) -> types.ModuleType:
    """A module object with a spec, so ``importlib.util.find_spec`` works."""
    module = types.ModuleType(name)
    module.__spec__ = importlib.machinery.ModuleSpec(name, None)
    return module


def _install_moabb(monkeypatch: pytest.MonkeyPatch) -> None:
    moabb = _module("moabb")
    datasets = _module("moabb.datasets")
    paradigms = _module("moabb.paradigms")
    datasets.PhysionetMI = object  # type: ignore[attr-defined]
    paradigms.LeftRightImagery = _FakeParadigm  # type: ignore[attr-defined]
    moabb.datasets = datasets  # type: ignore[attr-defined]
    moabb.paradigms = paradigms  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "moabb", moabb)
    monkeypatch.setitem(sys.modules, "moabb.datasets", datasets)
    monkeypatch.setitem(sys.modules, "moabb.paradigms", paradigms)


def test_load_moabb_builds_epoch_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_moabb(monkeypatch)
    record = NeuralDatasetProvider().load_moabb(subject_id=7, channels=["C3", "C4"])

    assert record.record_id == "moabb_PhysionetMI_subj07"
    assert record.num_epochs == N_EPOCHS
    assert record.epoch_samples == EPOCH_SAMPLES
    assert record.epoch_labels == ["left_hand", "right_hand", "left_hand"]
    assert record.epoch_sessions == ["0", "1", "2"]
    assert record.num_channels == N_CHANNELS
    session_record = NeuralDatasetProvider().load_moabb(
        subject_id=7, channels=["C3", "C4"], session_column="session"
    )
    assert session_record.epoch_sessions == ["0train", "1test", "0train"]
    assert record.sampling_rate == SAMPLING_RATE


def test_load_moabb_rejects_unknown_dataset(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_moabb(monkeypatch)
    with pytest.raises(ValueError, match="não encontrado"):
        NeuralDatasetProvider().load_moabb(dataset_name="NopeMI")


def test_load_moabb_rejects_unknown_paradigm(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_moabb(monkeypatch)
    with pytest.raises(ValueError, match="Paradigma"):
        NeuralDatasetProvider().load_moabb(paradigm_name="NopeImagery")


def test_load_moabb_without_library(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        "nios.data.neural_dataset_provider.importlib.util.find_spec", lambda _name: None
    )
    with pytest.raises(ImportError, match="moabb"):
        NeuralDatasetProvider().load_moabb()


def test_moabb_epochs_requires_epochs_object(monkeypatch: pytest.MonkeyPatch) -> None:
    class _BadParadigm:
        channels: list[str] | None = None

        def get_data(self, **_kwargs: Any) -> tuple[Any, Any, Any]:
            return [1, 2, 3], ["left"], None

    with pytest.raises(RuntimeError, match="Epochs"):
        provider_module.NeuralDatasetProvider._moabb_epochs(
            _BadParadigm(), object(), 1
        )


def test_load_physionet_uses_wfdb(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = SimpleNamespace(
        sig_name=["C3", "C4"],
        p_signal=np.zeros((N_SAMPLES, N_CHANNELS)),
        fs=SAMPLING_RATE,
    )
    monkeypatch.setitem(sys.modules, "wfdb", SimpleNamespace(rdrecord=lambda _path: raw))
    record = NeuralDatasetProvider().load_physionet("eegbci", "S001R03")

    assert record.record_id == "S001R03"
    assert record.channels == ["C3", "C4"]
    assert record.num_samples == N_SAMPLES
    assert record.checksum


def test_load_physionet_without_library(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "wfdb", None)
    with pytest.raises(ImportError, match="wfdb"):
        NeuralDatasetProvider().load_physionet("eegbci", "S001R03")


class _FakeRaw:
    ch_names: ClassVar[list[str]] = ["C3", "C4"]
    info: ClassVar[dict[str, float]] = {"sfreq": SAMPLING_RATE}

    def __getitem__(self, _item: Any) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros((N_CHANNELS, N_SAMPLES)), np.arange(N_SAMPLES)


def test_load_mne_uses_mne_reader(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_mne = SimpleNamespace(io=SimpleNamespace(read_raw=lambda *_a, **_k: _FakeRaw()))
    monkeypatch.setitem(sys.modules, "mne", fake_mne)
    path = tmp_path / "recording.edf"
    record = NeuralDatasetProvider().load_mne(str(path))

    assert record.record_id == "recording"
    assert record.num_channels == N_CHANNELS
    assert record.duration_seconds == pytest.approx(N_SAMPLES / SAMPLING_RATE)


def test_load_mne_without_library(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "mne", None)
    with pytest.raises(ImportError, match="mne"):
        NeuralDatasetProvider().load_mne("recording.edf")


def test_loaded_records_can_be_listed_exported_and_fetched(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_moabb(monkeypatch)
    provider = NeuralDatasetProvider()
    provider.load_moabb(subject_id=1)
    record_id = "moabb_PhysionetMI_subj01"

    assert provider.list_loaded_datasets() == [record_id]
    assert provider.get_record(record_id) is not None
    assert provider.get_record("missing") is None

    output = tmp_path / "nested" / "record.json"
    assert provider.export_record(record_id, str(output)) is True
    assert output.exists()
    assert provider.export_record("missing", str(output)) is False