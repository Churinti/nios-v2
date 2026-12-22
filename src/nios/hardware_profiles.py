"""Universal headset profiles and signal harmonization (v2.8).

Headsets differ in channel montage, sampling rate, reference and mains noise.
This module ships a catalog of common devices and a :class:`SignalHarmonizer`
that turns any of them into the decoder's canonical format:

* mains notch at 50 Hz or 60 Hz (RBJ biquad, no SciPy dependency);
* linear or polyphase resampling to the decoder sampling rate;
* channel selection and montage alignment by 10-20 electrode name;
* per-electrode quality diagnosis (``ok``, ``flatline``, ``railed`` and
  ``mains_noise``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from nios.data.motor_imagery import RIEMANN_CHANNELS

DEFAULT_MAINS_FREQ = 60.0
DEFAULT_TARGET_RATE = 250.0
MAX_NOTCH_HARMONIC = 3
MAINS_BAND_HZ = 1.0
MAINS_RATIO_THRESHOLD = 0.35
FLATLINE_PTP_UV = 1e-9
RAIL_FRACTION = 0.25
NYQUIST_MULTIPLIER = 2.0
RATE_EPSILON = 1e-9
MIN_FFT_SAMPLES = 16
NDIM_2D = 2
POLYPHASE_HALF_TAPS = 8
MIN_TAPS = 3
STATUS_OK = "ok"
STATUS_FLATLINE = "flatline"
STATUS_RAILED = "railed"
STATUS_MAINS = "mains_noise"

DEFAULT_MONTAGE_DISCLAIMER = (
    "Perfil de montagem teórica 10-20; não validado em bancada física."
)
MOTOR_CANONICAL_CHANNELS: tuple[str, ...] = RIEMANN_CHANNELS
MOTOR_STATUS_FULL = "full"
MOTOR_STATUS_PARTIAL = "partial"
MOTOR_STATUS_NONE = "none"
INCOMPATIBLE_MOTOR_MONTAGE = "incompatible_motor_montage"
TOPOGRAPHIC_WARNING_PARTIAL = (
    "Cobertura motora parcial: o perfil de montagem não cobre todos os canais "
    "motores canônicos; use apenas os canais disponíveis."
)
TOPOGRAPHIC_WARNING_NONE = (
    "Sem canais motores canônicos neste perfil de montagem; não usar para "
    "imagética motora."
)

ResampleMethod = Literal["linear", "poly"]

# Default per-status weights used by the quality-aware decoder (v2.9).
QUALITY_WEIGHTS: dict[str, float] = {
    STATUS_OK: 1.0,
    STATUS_MAINS: 0.5,
    STATUS_FLATLINE: 0.0,
    STATUS_RAILED: 0.0,
}
DEFAULT_MIN_CLEAN_CHANNELS = 3
INSUFFICIENT_CLEAN_CHANNELS = "insufficient_clean_channels"


class HardwareProfileError(ValueError):
    """Unknown headset, invalid montage or incompatible signal."""


@dataclass(frozen=True)
class HeadsetProfile:
    """Channel layout and sampling characteristics of a headset."""

    profile_id: str
    name: str
    manufacturer: str
    channels: tuple[str, ...]
    sampling_rate: float
    reference: str = "linked_mastoids"
    notes: str = ""
    hardware_validated: bool = False
    disclaimer: str = DEFAULT_MONTAGE_DISCLAIMER

    def __post_init__(self) -> None:
        if not isinstance(self.hardware_validated, bool):
            msg = f"{self.profile_id}: hardware_validated must be a bool"
            raise HardwareProfileError(msg)
        if not str(self.disclaimer).strip():
            msg = f"{self.profile_id}: disclaimer must not be empty"
            raise HardwareProfileError(msg)
        if not self.profile_id.strip():
            msg = "profile_id must not be empty"
            raise HardwareProfileError(msg)
        if not self.channels:
            msg = f"{self.profile_id}: at least one channel is required"
            raise HardwareProfileError(msg)
        if len(set(self.channels)) != len(self.channels):
            msg = f"{self.profile_id}: duplicate channel names"
            raise HardwareProfileError(msg)
        if self.sampling_rate <= 0:
            msg = f"{self.profile_id}: sampling_rate must be > 0"
            raise HardwareProfileError(msg)

    @property
    def num_channels(self) -> int:
        return len(self.channels)

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "name": self.name,
            "manufacturer": self.manufacturer,
            "channels": list(self.channels),
            "num_channels": self.num_channels,
            "sampling_rate": self.sampling_rate,
            "reference": self.reference,
            "notes": self.notes,
            "hardware_validated": self.hardware_validated,
            "disclaimer": self.disclaimer,
        }


HEADSET_PROFILES: tuple[HeadsetProfile, ...] = (
    HeadsetProfile(
        profile_id="openbci_cyton_8",
        name="OpenBCI Cyton 8-channel",
        manufacturer="OpenBCI",
        channels=("Fp1", "Fp2", "C3", "C4", "P7", "P8", "O1", "O2"),
        sampling_rate=250.0,
        reference="earlobe",
        notes="8 canais, ganho 24x, uso típico em pesquisa aberta.",
    ),
    HeadsetProfile(
        profile_id="openbci_daisy_16",
        name="OpenBCI Cyton + Daisy 16-channel",
        manufacturer="OpenBCI",
        channels=(
            "Fp1",
            "Fp2",
            "F7",
            "F3",
            "Fz",
            "F4",
            "F8",
            "T7",
            "C3",
            "Cz",
            "C4",
            "T8",
            "P7",
            "P3",
            "P4",
            "P8",
        ),
        sampling_rate=125.0,
        reference="earlobe",
        notes="Montagem 10-20 estendida; 125 Hz com Daisy ativo.",
    ),
    HeadsetProfile(
        profile_id="muse_4ch",
        name="InteraXon Muse 2 / S",
        manufacturer="InteraXon",
        channels=("TP9", "AF7", "AF8", "TP10"),
        sampling_rate=256.0,
        reference="linked_ears",
        notes="4 eletrodos seco, foco em frontal e temporal.",
    ),
    HeadsetProfile(
        profile_id="emotiv_epoc_14",
        name="Emotiv EPOC+ 14-channel",
        manufacturer="Emotiv",
        channels=(
            "AF3",
            "F7",
            "F3",
            "FC5",
            "T7",
            "P7",
            "O1",
            "O2",
            "P8",
            "T8",
            "FC6",
            "F4",
            "F8",
            "AF4",
        ),
        sampling_rate=128.0,
        reference="cms_drl",
        notes="14 canais com referência CMS/DRL.",
    ),
    HeadsetProfile(
        profile_id="neurosity_crown_8",
        name="Neurosity Crown 8-channel",
        manufacturer="Neurosity",
        channels=("CP3", "C3", "F5", "PO3", "PO4", "F6", "C4", "CP4"),
        sampling_rate=256.0,
        reference="linked_mastoids",
        notes="Foco em regiões motoras e parietais.",
    ),
    HeadsetProfile(
        profile_id="standard_10_20_22ch",
        name="Standard 10-20 (22 channels)",
        manufacturer="Generic",
        channels=(
            "Fp1",
            "Fp2",
            "F7",
            "F3",
            "Fz",
            "F4",
            "F8",
            "T7",
            "C3",
            "Cz",
            "C4",
            "T8",
            "P7",
            "P3",
            "Pz",
            "P4",
            "P8",
            "O1",
            "Oz",
            "O2",
            "FC3",
            "FC4",
        ),
        sampling_rate=250.0,
        reference="average",
        notes="Montagem laboratorial completa em 10-20.",
    ),
    HeadsetProfile(
        profile_id="ganglion_4ch",
        name="OpenBCI Ganglion 4-channel",
        manufacturer="OpenBCI",
        channels=("Fp1", "Fp2", "O1", "O2"),
        sampling_rate=200.0,
        reference="linked_ears",
        notes=(
            "Montagem 10-20 frontal/occipital; sem canais motores canônicos, "
            "não serve para imagética motora no NIOS sem remontagem."
        ),
    ),
    HeadsetProfile(
        profile_id="unicorn_8ch",
        name="g.tec Unicorn Hybrid Black 8-channel",
        manufacturer="g.tec medical engineering",
        channels=("Fz", "C3", "Cz", "C4", "Pz", "Oz", "PO7", "PO8"),
        sampling_rate=250.0,
        reference="linked_ears",
        notes=(
            "Montagem 10-20 mista; inclui C3, Cz e C4 (cobertura motora parcial)."
        ),
    ),
)

_PROFILES_BY_ID: dict[str, HeadsetProfile] = {
    profile.profile_id: profile for profile in HEADSET_PROFILES
}


def list_headset_profiles() -> tuple[HeadsetProfile, ...]:
    """Return the built-in headset catalog in declaration order."""
    return HEADSET_PROFILES


@dataclass(frozen=True)
class MotorCoverage:
    """Cobertura dos canais motores canônicos em um perfil/montagem."""

    available: tuple[str, ...]
    missing: tuple[str, ...]
    coverage_ratio: float
    status: str
    compatible: bool
    reason: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "available": list(self.available),
            "missing": list(self.missing),
            "coverage_ratio": self.coverage_ratio,
            "status": self.status,
            "compatible": self.compatible,
            "reason": self.reason,
        }


def assess_motor_coverage(
    profile_or_channels: HeadsetProfile | str | Sequence[str],
) -> MotorCoverage:
    """Avalia cobertura motora canônica (nomes sem diferenciar maiúsculas)."""
    if isinstance(profile_or_channels, HeadsetProfile):
        channels: tuple[str, ...] = profile_or_channels.channels
    elif isinstance(profile_or_channels, str):
        channels = get_headset_profile(profile_or_channels).channels
    else:
        channels = tuple(str(name) for name in profile_or_channels)
    if not channels:
        msg = "at least one channel is required for motor coverage"
        raise HardwareProfileError(msg)
    lowered = {name.lower() for name in channels}
    available = tuple(
        channel
        for channel in MOTOR_CANONICAL_CHANNELS
        if channel.lower() in lowered
    )
    missing = tuple(
        channel
        for channel in MOTOR_CANONICAL_CHANNELS
        if channel.lower() not in lowered
    )
    ratio = len(available) / len(MOTOR_CANONICAL_CHANNELS)
    if not available:
        status = MOTOR_STATUS_NONE
        reason: str | None = INCOMPATIBLE_MOTOR_MONTAGE
    elif missing:
        status = MOTOR_STATUS_PARTIAL
        reason = None
    else:
        status = MOTOR_STATUS_FULL
        reason = None
    return MotorCoverage(
        available=available,
        missing=missing,
        coverage_ratio=float(ratio),
        status=status,
        compatible=reason is None,
        reason=reason,
    )


def _incompatible_motor_message(coverage: MotorCoverage) -> str:
    missing = ", ".join(coverage.missing)
    return f"{INCOMPATIBLE_MOTOR_MONTAGE}: perfil sem canais motores canônicos (missing: {missing})"


def _topographic_warning(coverage: MotorCoverage) -> str | None:
    if coverage.status == MOTOR_STATUS_NONE:
        return TOPOGRAPHIC_WARNING_NONE
    if coverage.status == MOTOR_STATUS_PARTIAL:
        return TOPOGRAPHIC_WARNING_PARTIAL
    return None


def get_headset_profile(profile: str | HeadsetProfile) -> HeadsetProfile:
    """Resolve a profile id (or pass a profile through)."""
    if isinstance(profile, HeadsetProfile):
        return profile
    try:
        return _PROFILES_BY_ID[profile]
    except KeyError as exc:
        msg = f"unknown headset profile {profile!r}; known: {sorted(_PROFILES_BY_ID)}"
        raise HardwareProfileError(msg) from exc


@dataclass(frozen=True)
class ChannelQuality:
    """Quality diagnosis of one electrode."""

    channel: str
    status: str
    rms_uv: float
    ptp_uv: float
    mains_ratio: float
    detail: str

    @property
    def ok(self) -> bool:
        return self.status == STATUS_OK

    def to_dict(self) -> dict[str, Any]:
        return {
            "channel": self.channel,
            "status": self.status,
            "ok": self.ok,
            "rms_uv": self.rms_uv,
            "ptp_uv": self.ptp_uv,
            "mains_ratio": self.mains_ratio,
            "detail": self.detail,
        }


@dataclass(frozen=True)
class HarmonizedSignal:
    """Signal after notch, resampling and channel alignment."""

    data: npt.NDArray[np.float64]
    channels: tuple[str, ...]
    sampling_rate: float
    source_rate: float
    profile_id: str
    quality: tuple[ChannelQuality, ...]
    metadata: dict[str, Any]

    @property
    def shape(self) -> tuple[int, int]:
        return (self.data.shape[0], self.data.shape[1])

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "channels": list(self.channels),
            "sampling_rate": self.sampling_rate,
            "source_rate": self.source_rate,
            "shape": list(self.shape),
            "quality": [quality.to_dict() for quality in self.quality],
            "metadata": dict(self.metadata),
        }


def _as_2d(data: Any) -> npt.NDArray[np.float64]:
    array = np.asarray(data, dtype=float)
    if array.ndim == 1:
        array = array.reshape(1, -1)
    if array.ndim != NDIM_2D:
        msg = f"signal must be 1D or 2D (channels, samples), got shape {array.shape}"
        raise HardwareProfileError(msg)
    if array.shape[1] == 0:
        msg = "signal must contain at least one sample"
        raise HardwareProfileError(msg)
    if not np.all(np.isfinite(array)):
        msg = "signal contains NaN or infinite values"
        raise HardwareProfileError(msg)
    return array


def _validate_mains(mains_freq: float) -> float:
    if mains_freq not in (50.0, 60.0):
        msg = f"mains_freq must be 50.0 or 60.0 Hz, got {mains_freq}"
        raise HardwareProfileError(msg)
    return float(mains_freq)


def _mains_basis(
    samples: int, sampling_rate: float, mains_freq: float
) -> npt.NDArray[np.float64]:
    time = np.arange(samples) / sampling_rate
    columns: list[npt.NDArray[np.float64]] = [np.ones(samples)]
    for harmonic in range(1, MAX_NOTCH_HARMONIC + 1):
        frequency = mains_freq * harmonic
        if frequency >= sampling_rate / NYQUIST_MULTIPLIER:
            break
        columns.append(np.asarray(np.sin(2.0 * np.pi * frequency * time), dtype=float))
        columns.append(np.asarray(np.cos(2.0 * np.pi * frequency * time), dtype=float))
    return np.asarray(np.column_stack(columns), dtype=float)


def notch_filter(
    data: Any,
    sampling_rate: float,
    mains_freq: float = DEFAULT_MAINS_FREQ,
) -> npt.NDArray[np.float64]:
    """Remove mains (fundamental and harmonics) with a least-squares notch."""
    was_1d = np.asarray(data).ndim == 1
    array = _as_2d(data)
    mains = _validate_mains(mains_freq)
    if sampling_rate <= NYQUIST_MULTIPLIER * mains:
        msg = (
            f"sampling_rate {sampling_rate} Hz is too low for a {mains} Hz notch "
            "(Nyquist)"
        )
        raise HardwareProfileError(msg)
    basis = _mains_basis(array.shape[1], sampling_rate, mains)
    filtered = np.empty_like(array)
    for row_index, row in enumerate(array):
        coefficients, *_ = np.linalg.lstsq(basis, row, rcond=None)
        fitted = basis @ coefficients
        filtered[row_index] = row - fitted + coefficients[0]
    return filtered[0] if was_1d else filtered


def _lowpass_taps(up: int) -> npt.NDArray[np.float64]:
    half = max(POLYPHASE_HALF_TAPS * up, MIN_TAPS)
    time = np.arange(-half, half + 1, dtype=float)
    cutoff = 0.5 / up
    taps = 2.0 * cutoff * np.sinc(2.0 * cutoff * time) * np.hamming(time.size)
    return np.asarray(taps / taps.sum(), dtype=float)


def resample_signal(
    data: Any,
    source_rate: float,
    target_rate: float,
    *,
    method: ResampleMethod = "poly",
) -> npt.NDArray[np.float64]:
    """Resample channels to ``target_rate`` (polyphase FIR or linear)."""
    array = _as_2d(data)
    if source_rate <= 0 or target_rate <= 0:
        msg = "source_rate and target_rate must be > 0"
        raise HardwareProfileError(msg)
    if method not in ("linear", "poly"):
        msg = f"method must be 'linear' or 'poly', got {method!r}"
        raise HardwareProfileError(msg)
    if abs(source_rate - target_rate) < RATE_EPSILON:
        return array.copy()
    samples = array.shape[1]
    expected = max(1, round(samples * target_rate / source_rate))
    if method == "linear":
        source_positions = np.arange(samples, dtype=float)
        target_positions = np.linspace(0.0, samples - 1, expected)
        linear = [
            np.interp(target_positions, source_positions, row) for row in array
        ]
        return np.asarray(np.vstack(linear), dtype=float)

    ratio = Fraction(target_rate / source_rate).limit_denominator(1000)
    up, down = ratio.numerator, ratio.denominator
    if up <= 0 or down <= 0:
        msg = f"could not derive a rational ratio for {source_rate} -> {target_rate}"
        raise HardwareProfileError(msg)
    taps = _lowpass_taps(up)
    offset = (taps.size - 1) // 2
    resampled = np.empty((array.shape[0], expected))
    for row_index, row in enumerate(array):
        upsampled = np.zeros(samples * up)
        upsampled[::up] = row * up
        filtered = np.convolve(upsampled, taps, mode="full")
        decimated = filtered[offset::down]
        if decimated.size < expected:
            decimated = np.pad(decimated, (0, expected - decimated.size), mode="edge")
        resampled[row_index] = decimated[:expected]
    return resampled


def _mains_ratio(
    row: npt.NDArray[np.float64], sampling_rate: float, mains_freq: float
) -> float:
    if row.size < MIN_FFT_SAMPLES:
        return 0.0
    windowed = row - row.mean()
    windowed = windowed * np.hanning(windowed.size)
    spectrum = np.abs(np.fft.rfft(windowed)) ** 2
    freqs = np.fft.rfftfreq(windowed.size, d=1.0 / sampling_rate)
    band = (freqs >= mains_freq - MAINS_BAND_HZ) & (freqs <= mains_freq + MAINS_BAND_HZ)
    total = float(spectrum[1:].sum())
    if total <= 0.0:
        return 0.0
    return float(spectrum[band].sum()) / total


def _diagnose(
    row: npt.NDArray[np.float64],
    channel: str,
    sampling_rate: float,
    mains_freq: float,
) -> ChannelQuality:
    rms = float(np.sqrt(np.mean(np.square(row))))
    ptp = float(np.max(row) - np.min(row))
    ratio = _mains_ratio(row, sampling_rate, mains_freq)
    if ptp <= FLATLINE_PTP_UV:
        return ChannelQuality(
            channel, STATUS_FLATLINE, rms, ptp, ratio, "sinal constante (flatline)"
        )
    extremes = np.isclose(row, np.max(row)) | np.isclose(row, np.min(row))
    if float(np.mean(extremes)) >= RAIL_FRACTION:
        return ChannelQuality(
            channel, STATUS_RAILED, rms, ptp, ratio, "amplificador saturando (railed)"
        )
    if ratio >= MAINS_RATIO_THRESHOLD:
        return ChannelQuality(
            channel,
            STATUS_MAINS,
            rms,
            ptp,
            ratio,
            f"dominância de {mains_freq:g} Hz (ratio={ratio:.2f})",
        )
    return ChannelQuality(channel, STATUS_OK, rms, ptp, ratio, "eletrodo saudável")


def assess_channel_quality(
    data: Any,
    sampling_rate: float,
    *,
    channel_names: tuple[str, ...] | list[str] | None = None,
    mains_freq: float = DEFAULT_MAINS_FREQ,
) -> tuple[ChannelQuality, ...]:
    """Diagnose each electrode as ok, flatline, railed or mains_noise."""
    array = _as_2d(data)
    mains = _validate_mains(mains_freq)
    if sampling_rate <= 0:
        msg = "sampling_rate must be > 0"
        raise HardwareProfileError(msg)
    if channel_names is not None and len(channel_names) != array.shape[0]:
        msg = "channel_names must match the number of signal rows"
        raise HardwareProfileError(msg)
    names = tuple(channel_names) if channel_names is not None else tuple(
        f"ch{index + 1}" for index in range(array.shape[0])
    )
    return tuple(
        _diagnose(row, name, sampling_rate, mains)
        for row, name in zip(array, names, strict=True)
    )


@dataclass(frozen=True)
class ChannelWeights:
    """Per-channel weights derived from an electrode quality diagnosis."""

    weights: tuple[float, ...]
    effective_channels: int
    clean_ratio: float
    rejected: tuple[str, ...]
    reason: str | None

    @property
    def sufficient(self) -> bool:
        return self.reason is None

    def to_dict(self) -> dict[str, Any]:
        return {
            "weights": list(self.weights),
            "effective_channels": self.effective_channels,
            "clean_ratio": self.clean_ratio,
            "rejected": list(self.rejected),
            "reason": self.reason,
            "sufficient": self.sufficient,
        }


class ChannelQualityWeighter:
    """Turn ``assess_channel_quality`` output into decoder channel weights (v2.9).

    ``ok`` keeps the electrode (1.0), ``mains_noise`` halves it (0.5 by
    default) and ``flatline``/``railed`` are rejected (0.0). A decoder must not
    emit a confident prediction from too few clean electrodes: when the number
    of surviving channels drops below ``min_clean_channels`` the caller gets
    ``reason="insufficient_clean_channels"``.
    """

    def __init__(
        self,
        *,
        ok_weight: float = 1.0,
        mains_weight: float = 0.5,
        min_clean_channels: int = DEFAULT_MIN_CLEAN_CHANNELS,
    ) -> None:
        if min_clean_channels < 1:
            msg = f"min_clean_channels must be >= 1, got {min_clean_channels}"
            raise HardwareProfileError(msg)
        if not 0.0 <= mains_weight <= ok_weight:
            msg = "mains_weight must be within [0, ok_weight]"
            raise HardwareProfileError(msg)
        self.ok_weight = float(ok_weight)
        self.mains_weight = float(mains_weight)
        self.min_clean_channels = int(min_clean_channels)

    def weight_for(self, status: str) -> float:
        """Weight of one electrode status (unknown statuses are rejected)."""
        if status == STATUS_OK:
            return self.ok_weight
        if status == STATUS_MAINS:
            return self.mains_weight
        return QUALITY_WEIGHTS.get(status, 0.0)

    def weights_for(self, quality: Any) -> ChannelWeights:
        """Weights for a sequence of :class:`ChannelQuality` records."""
        entries = tuple(quality)
        if not entries:
            msg = "at least one ChannelQuality is required"
            raise HardwareProfileError(msg)
        weights = tuple(self.weight_for(entry.status) for entry in entries)
        effective = sum(1 for weight in weights if weight > 0.0)
        clean_ratio = float(sum(weights)) / float(len(weights))
        rejected = tuple(
            entry.channel for entry, weight in zip(entries, weights, strict=True) if weight <= 0.0
        )
        reason = (
            None
            if effective >= self.min_clean_channels
            else INSUFFICIENT_CLEAN_CHANNELS
        )
        return ChannelWeights(
            weights=weights,
            effective_channels=effective,
            clean_ratio=clean_ratio,
            rejected=rejected,
            reason=reason,
        )

    def apply(
        self, data: Any, quality: Any
    ) -> tuple[npt.NDArray[np.float64], ChannelWeights]:
        """Multiply each channel row by its weight (shape is preserved)."""
        array = _as_2d(data)
        weights = self.weights_for(quality)
        if len(weights.weights) != array.shape[0]:
            msg = "quality length must match the number of signal rows"
            raise HardwareProfileError(msg)
        factor = np.asarray(weights.weights, dtype=float)[:, np.newaxis]
        return array * factor, weights


class SignalHarmonizer:
    """Convert a headset recording to the canonical decoder signal."""

    def __init__(  # noqa: PLR0913 - explicit montage configuration
        self,
        profile: str | HeadsetProfile = "openbci_cyton_8",
        target_rate: float = DEFAULT_TARGET_RATE,
        *,
        mains_freq: float = DEFAULT_MAINS_FREQ,
        target_channels: tuple[str, ...] | list[str] | None = None,
        method: ResampleMethod = "poly",
        apply_notch: bool = True,
        motor_mode: bool = False,
    ) -> None:
        self.profile = get_headset_profile(profile)
        if target_rate <= 0:
            msg = f"target_rate must be > 0, got {target_rate}"
            raise HardwareProfileError(msg)
        if target_rate <= NYQUIST_MULTIPLIER * _validate_mains(mains_freq):
            msg = (
                f"target_rate {target_rate} Hz cannot represent a {mains_freq} Hz notch "
                "(Nyquist)"
            )
            raise HardwareProfileError(msg)
        if method not in ("linear", "poly"):
            msg = f"method must be 'linear' or 'poly', got {method!r}"
            raise HardwareProfileError(msg)
        self.motor_mode = bool(motor_mode)
        if target_channels is not None:
            requested = tuple(target_channels)
        elif self.motor_mode:
            requested = assess_motor_coverage(self.profile).available
        else:
            requested = self.profile.channels
        missing = [channel for channel in requested if channel not in self.profile.channels]
        if missing:
            msg = f"channels {missing} are not in {self.profile.profile_id}"
            raise HardwareProfileError(msg)
        if self.motor_mode:
            profile_coverage = assess_motor_coverage(self.profile)
            requested_lower = {channel.lower() for channel in requested}
            selected = tuple(
                channel
                for channel in profile_coverage.available
                if channel.lower() in requested_lower
            )
            if not selected:
                raise HardwareProfileError(
                    _incompatible_motor_message(profile_coverage)
                )
            requested = selected
        self.target_rate = float(target_rate)
        self.mains_freq = float(mains_freq)
        self.target_channels = requested
        self.method = method
        self.apply_notch = apply_notch

    def harmonize(
        self,
        data: Any,
        *,
        channel_names: tuple[str, ...] | list[str] | None = None,
    ) -> HarmonizedSignal:
        """Align channels, notch the mains and resample to ``target_rate``."""
        array = _as_2d(data)
        if channel_names is not None:
            source_channels = tuple(channel_names)
            if len(source_channels) != array.shape[0]:
                msg = "channel_names must match the number of signal rows"
                raise HardwareProfileError(msg)
        elif array.shape[0] == len(self.profile.channels):
            source_channels = self.profile.channels
        elif array.shape[0] == len(self.target_channels):
            source_channels = self.target_channels
        else:
            msg = (
                f"expected {len(self.profile.channels)} rows for {self.profile.profile_id}, "
                f"got {array.shape[0]}; pass channel_names to align"
            )
            raise HardwareProfileError(msg)
        missing = [
            channel for channel in self.target_channels if channel not in source_channels
        ]
        if missing:
            msg = f"source signal is missing channels {missing}"
            raise HardwareProfileError(msg)
        order = [source_channels.index(channel) for channel in self.target_channels]
        array = array[order]
        aligned = self.target_channels
        coverage = assess_motor_coverage(aligned)
        if self.motor_mode and not coverage.compatible:
            raise HardwareProfileError(_incompatible_motor_message(coverage))

        quality = assess_channel_quality(
            array,
            self.profile.sampling_rate,
            channel_names=aligned,
            mains_freq=self.mains_freq,
        )
        processed = notch_filter(
            array, self.profile.sampling_rate, self.mains_freq
        ) if self.apply_notch else array
        resampled = resample_signal(
            processed, self.profile.sampling_rate, self.target_rate, method=self.method
        )
        return HarmonizedSignal(
            data=resampled,
            channels=aligned,
            sampling_rate=self.target_rate,
            source_rate=self.profile.sampling_rate,
            profile_id=self.profile.profile_id,
            quality=quality,
            metadata={
                "mains_freq": self.mains_freq,
                "notch": self.apply_notch,
                "resample_method": self.method,
                "source_channels": list(self.profile.channels),
                "motor_mode": self.motor_mode,
                "motor_status": coverage.status,
                "motor_channels_available": list(coverage.available),
                "motor_channels_missing": list(coverage.missing),
                "motor_coverage_ratio": coverage.coverage_ratio,
                "motor_channels_selected": (
                    list(coverage.available) if self.motor_mode else None
                ),
                "topographic_warning": _topographic_warning(coverage),
                "hardware_validated": self.profile.hardware_validated,
                "disclaimer": self.profile.disclaimer,
            },
        )
