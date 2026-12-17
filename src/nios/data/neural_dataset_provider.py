# NIOS_v2/src/nios/data/neural_dataset_provider.py
"""Provedor de datasets neurais científicos (PhysioNet, OpenNeuro, MOABB, MNE-Python).

Este módulo fornece integração com repositórios públicos de sinais neurais
para treinamento, validação e benchmarking de modelos de decodificação neural.
"""

from __future__ import annotations

import hashlib
import importlib.util
import inspect
import json
import logging
import math
import random
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

# get_data do MOABB retorna (epochs, labels, metadata) nas versões atuais.
MOABB_RESULT_FIELDS = 3


class DatasetSource(Enum):
    """Fontes de dados suportadas."""
    SYNTHETIC = "synthetic"
    PHYSIONET = "physionet"
    OPENNEURO = "openneuro"
    MOABB = "moabb"
    MNE = "mne"


@dataclass
class NeuralRecord:
    """Registro de sinal neural com metadados completos."""
    record_id: str
    source: DatasetSource
    data: list[list[float]]
    sampling_rate: float
    channels: list[str]
    units: str = "microvolts"
    timestamp: str | None = None
    participant_id: str | None = None
    modality: str = "EEG"
    quality_score: float = 1.0
    artifacts: list[str] = field(default_factory=list)
    provenance: str = "unknown"
    checksum: str = ""
    # Dados rotulados por época (ex.: datasets MOABB): um rótulo por epoch, o
    # número de amostras de cada epoch e a sessão/run de origem (para splits
    # intra-sujeito sem vazamento).
    epoch_labels: list[str] = field(default_factory=list)
    epoch_samples: int = 0
    epoch_sessions: list[str] = field(default_factory=list)

    @property
    def num_epochs(self) -> int:
        return len(self.epoch_labels)

    @property
    def num_channels(self) -> int:
        return len(self.channels)

    @property
    def num_samples(self) -> int:
        if not self.data:
            return 0
        return len(self.data[0])

    @property
    def duration_seconds(self) -> float:
        if self.sampling_rate <= 0:
            return 0.0
        return self.num_samples / self.sampling_rate

    def compute_checksum(self) -> str:
        """Calcula checksum SHA-256 dos dados para integridade."""
        hasher = hashlib.sha256()
        for channel in self.data:
            for sample in channel:
                hasher.update(str(sample).encode("utf-8"))
        return hasher.hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return {
            "record_id": self.record_id,
            "source": self.source.value,
            "num_channels": self.num_channels,
            "num_samples": self.num_samples,
            "sampling_rate": self.sampling_rate,
            "channels": self.channels,
            "units": self.units,
            "timestamp": self.timestamp,
            "participant_id": self.participant_id,
            "modality": self.modality,
            "quality_score": self.quality_score,
            "artifacts": self.artifacts,
            "provenance": self.provenance,
            "checksum": self.checksum,
            "epoch_labels": self.epoch_labels,
            "epoch_samples": self.epoch_samples,
            "epoch_sessions": self.epoch_sessions,
            "data": self.data,
        }


class NeuralDatasetProvider:
    """Provedor de datasets neurais com suporte a múltiplas fontes científicas."""

    def __init__(self, cache_dir: str | None = None) -> None:
        self.cache_dir = Path(cache_dir) if cache_dir else Path.home() / ".nios" / "datasets"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._loaded: dict[str, NeuralRecord] = {}
        self._rng = random.Random(42)

    def load_synthetic(
        self,
        num_channels: int = 8,
        num_samples: int = 1000,
        sampling_rate: float = 250.0,
        participant_id: str = "synthetic",
        seed: int = 42,
    ) -> NeuralRecord:
        """Gera um registro sintético com padrões neurais realistas."""
        rng = random.Random(seed)
        record_id = f"synthetic_{participant_id}_{seed}"

        # Gera sinais por canal com ritmos neurais simulados
        data: list[list[float]] = []
        for _ch_idx in range(num_channels):
            channel_data: list[float] = []
            for i in range(num_samples):
                t = i / sampling_rate
                # Alfa (8-12 Hz), Beta (13-30 Hz), Theta (4-7 Hz)
                signal = (
                    50.0 * math.sin(2 * math.pi * 10 * t)  # Alfa
                    + 20.0 * math.sin(2 * math.pi * 20 * t)  # Beta
                    + 10.0 * math.sin(2 * math.pi * 5 * t)  # Theta
                    + rng.gauss(0, 5.0)  # Ruído
                )
                channel_data.append(signal)
            data.append(channel_data)

        channels = [f"EEG {ch_idx:03d}" for ch_idx in range(num_channels)]
        record = NeuralRecord(
            record_id=record_id,
            source=DatasetSource.SYNTHETIC,
            data=data,
            sampling_rate=sampling_rate,
            channels=channels,
            participant_id=participant_id,
            provenance="NIOS Synthetic Generator",
            quality_score=0.95,
        )
        record.checksum = record.compute_checksum()
        self._loaded[record_id] = record
        logger.info(
            "Registro sintético carregado: %s (%d canais, %d amostras)",
            record_id,
            num_channels,
            num_samples,
        )
        return record

    def load_physionet(
        self,
        dataset_name: str,
        record_id: str,
        channels: list[str] | None = None,
    ) -> NeuralRecord:
        """Carrega dados do PhysioNet (requer biblioteca wfdb)."""
        try:
            import wfdb  # noqa: PLC0415
        except ImportError as exc:
            msg = (
                "A biblioteca 'wfdb' é necessária para carregar dados do PhysioNet. "
                "Instale com: pip install wfdb"
            )
            raise ImportError(msg) from exc

        record = wfdb.rdrecord(f"{dataset_name}/{record_id}")
        available_channels = record.sig_name
        if channels is None:
            channels = available_channels

        data = record.p_signal.T.tolist()
        sampling_rate = float(record.fs)

        neural_record = NeuralRecord(
            record_id=record_id,
            source=DatasetSource.PHYSIONET,
            data=data,
            sampling_rate=sampling_rate,
            channels=list(channels),
            participant_id=record_id,
            provenance="PhysioNet",
        )
        neural_record.checksum = neural_record.compute_checksum()
        self._loaded[record_id] = neural_record
        return neural_record

    def load_mne(
        self,
        dataset_path: str,
        channels: list[str] | None = None,
    ) -> NeuralRecord:
        """Carrega dados usando MNE-Python (EDF, FIF, BDF, GDF, etc.)."""
        try:
            import mne  # noqa: PLC0415
        except ImportError as exc:
            msg = (
                "A biblioteca 'mne' é necessária para carregar dados via MNE-Python. "
                "Instale com: pip install mne"
            )
            raise ImportError(msg) from exc

        raw = mne.io.read_raw(dataset_path, preload=True, verbose=False)
        available_channels = raw.ch_names
        if channels is None:
            channels = available_channels

        data, _times = raw[:, :]
        sampling_rate = float(raw.info["sfreq"])

        record_id = Path(dataset_path).stem
        # MNE já entrega (canais, amostras) — não transpor.
        neural_record = NeuralRecord(
            record_id=record_id,
            source=DatasetSource.MNE,
            data=np.asarray(data, dtype=float).tolist(),
            sampling_rate=sampling_rate,
            channels=list(channels),
            provenance="MNE-Python",
        )
        neural_record.checksum = neural_record.compute_checksum()
        self._loaded[record_id] = neural_record
        return neural_record

    def load_moabb(  # noqa: PLR0913
        self,
        dataset_name: str = "PhysionetMI",
        subject_id: int = 1,
        paradigm_name: str = "LeftRightImagery",
        channels: list[str] | None = None,
        events: list[str] | None = None,
        n_classes: int | None = None,
        session_column: str | None = None,
        **paradigm_kwargs: Any,
    ) -> NeuralRecord:
        """Carrega um sujeito real de um dataset MOABB, época a época.

        Os epochs são concatenados ao longo do tempo (canais x amostras) e os
        rótulos ficam em ``record.epoch_labels``, com ``record.epoch_samples``
        permitindo reconstruir as janelas via ``trials_from_epochs``.

        Suporta paradigmas multiclasse (ex.: BNCI2014_001 com 4 classes) via
        ``events``/``n_classes`` (repasados ao construtor do paradigma).
        """
        if importlib.util.find_spec("moabb") is None:
            msg = (
                "A biblioteca 'moabb' é necessária para carregar dados via MOABB. "
                "Instale com: pip install moabb"
            )
            raise ImportError(msg)

        import moabb.datasets as moabb_datasets  # noqa: PLC0415 - dependência opcional
        import moabb.paradigms as moabb_paradigms  # noqa: PLC0415

        dataset_cls = getattr(moabb_datasets, dataset_name, None)
        if dataset_cls is None:
            msg = (
                f"Dataset MOABB {dataset_name!r} não encontrado. "
                "Use, por exemplo, 'PhysionetMI' ou 'BNCI2014_001'."
            )
            raise ValueError(msg)

        paradigm_cls = getattr(moabb_paradigms, paradigm_name, None)
        if paradigm_cls is None:
            msg = (
                f"Paradigma MOABB {paradigm_name!r} não encontrado. "
                "Use, por exemplo, 'LeftRightImagery' ou 'MotorImagery'."
            )
            raise ValueError(msg)

        # Defaults para o paradigma de 4 classes no BNCI2014_001.
        if dataset_name == "BNCI2014_001" and paradigm_name == "MotorImagery" and events is None:
            events = ["left_hand", "right_hand", "feet", "tongue"]

        kwargs: dict[str, Any] = dict(paradigm_kwargs)
        if events is not None:
            kwargs["events"] = list(events)
        if n_classes is not None:
            kwargs["n_classes"] = n_classes
        elif events is not None:
            kwargs["n_classes"] = len(events)
        if channels:
            kwargs["channels"] = list(channels)

        # Filtra kwargs não aceitos pelo construtor do paradigma.
        try:
            sig = inspect.signature(paradigm_cls.__init__)
            accepted = set(sig.parameters) - {"self"}
        except (TypeError, ValueError):
            accepted = set(kwargs)
        filtered = {key: value for key, value in kwargs.items() if key in accepted}

        dataset = dataset_cls()
        paradigm = paradigm_cls(**filtered)
        # Compatibilidade: se channels não foi aceito, seta como atributo.
        if channels and "channels" not in accepted and hasattr(paradigm, "channels"):
            paradigm.channels = list(channels)

        epochs, labels, metadata = self._moabb_epochs(paradigm, dataset, subject_id)
        data_array = np.asarray(epochs.get_data(copy=False), dtype=float)
        num_epochs, num_channels, epoch_samples = data_array.shape

        # Concatena os epochs por canal: o registro permanece canal x amostras.
        concatenated = [
            np.concatenate(data_array[:, channel_index, :], axis=0).tolist()
            for channel_index in range(num_channels)
        ]

        record_id = f"moabb_{dataset_name}_subj{subject_id:02d}"
        neural_record = NeuralRecord(
            record_id=record_id,
            source=DatasetSource.MOABB,
            data=concatenated,
            sampling_rate=float(epochs.info["sfreq"]),
            channels=list(epochs.ch_names),
            participant_id=f"subj{subject_id:02d}",
            modality="EEG",
            provenance=f"MOABB {dataset_name} / {paradigm_name}",
            epoch_labels=[str(label) for label in labels],
            epoch_samples=int(epoch_samples),
            epoch_sessions=self._moabb_sessions(metadata, num_epochs, session_column),
        )
        neural_record.checksum = neural_record.compute_checksum()
        self._loaded[record_id] = neural_record
        logger.info(
            "Registro MOABB carregado: %s (%d epochs, %d canais, %d Hz)",
            record_id,
            num_epochs,
            num_channels,
            neural_record.sampling_rate,
        )
        return neural_record

    @staticmethod
    def _moabb_epochs(
        paradigm: Any, dataset: Any, subject_id: int
    ) -> tuple[Any, Any, Any]:
        """Obtém os epochs do MOABB aceitando as variações de retorno da API."""
        result = paradigm.get_data(
            dataset=dataset, subjects=[subject_id], return_epochs=True
        )
        # MOABB retorna (epochs, labels, metadata[, extra]) conforme a versão.
        epochs = result[0]
        labels = result[1]
        metadata = result[2] if len(result) >= MOABB_RESULT_FIELDS else None
        if not hasattr(epochs, "get_data"):
            msg = (
                "MOABB não retornou um objeto Epochs; verifique a versão do MOABB "
                "e o parâmetro return_epochs."
            )
            raise RuntimeError(msg)
        return epochs, labels, metadata

    @staticmethod
    def _moabb_sessions(
        metadata: Any, num_epochs: int, column: str | None = None
    ) -> list[str]:
        """Extrai a sessão/run de cada epoch, se o MOABB fornecer metadados.

        Sem ``column``, prefere ``run`` e depois ``session``. Passe ``column``
        (por exemplo ``"session"``) para escolher a coluna explicitamente.
        """
        if metadata is not None and hasattr(metadata, "columns"):
            columns = (column,) if column else ("run", "session")
            for name in columns:
                if name in metadata.columns:
                    values = [str(value) for value in metadata[name].tolist()]
                    if len(values) == num_epochs:
                        return values
        return ["s1"] * num_epochs

    def list_loaded_datasets(self) -> list[str]:
        """Retorna lista de IDs de registros carregados."""
        return list(self._loaded.keys())

    def get_record(self, record_id: str) -> NeuralRecord | None:
        """Retorna um registro carregado pelo ID."""
        return self._loaded.get(record_id)

    def export_record(self, record_id: str, output_path: str) -> bool:
        """Exporta um registro para arquivo JSON."""
        record = self._loaded.get(record_id)
        if record is None:
            return False
        output_file = Path(output_path)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        with output_file.open("w", encoding="utf-8") as f:
            json.dump(record.to_dict(), f, indent=2, ensure_ascii=False)
        return True