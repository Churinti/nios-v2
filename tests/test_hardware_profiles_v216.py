"""Perfis de montagem e mapeamento topográfico (v2.16, Frente 8)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from nios.data.motor_imagery import RIEMANN_CHANNELS
from nios.hardware_profiles import (
    DEFAULT_MONTAGE_DISCLAIMER,
    HEADSET_PROFILES,
    MOTOR_CANONICAL_CHANNELS,
    HardwareProfileError,
    HeadsetProfile,
    MotorCoverage,
    SignalHarmonizer,
    assess_motor_coverage,
    get_headset_profile,
    list_headset_profiles,
)
from nios.labs import research_lab

WARNING_LABEL = "perfil de montagem; não validado em hardware físico"
NONE_WARNING = (
    "Sem canais motores canônicos neste perfil de montagem; "
    "não usar para imagética motora."
)
PARTIAL_WARNING = (
    "Cobertura motora parcial: o perfil de montagem não cobre todos os "
    "canais motores canônicos; use apenas os canais disponíveis."
)


def _custom_profile(channels: tuple[str, ...] = RIEMANN_CHANNELS) -> HeadsetProfile:
    return HeadsetProfile(
        profile_id="custom_motor",
        name="Custom motor",
        manufacturer="Test",
        channels=channels,
        sampling_rate=250.0,
    )


def _random_signal(profile: HeadsetProfile, seconds: float = 1.0) -> np.ndarray:
    rng = np.random.default_rng(11)
    samples = int(profile.sampling_rate * seconds)
    return rng.normal(0.0, 10.0, (profile.num_channels, samples))


def test_new_profiles_and_transparency_metadata() -> None:
    profiles = list_headset_profiles()
    assert len(profiles) == 8
    ganglion = get_headset_profile("ganglion_4ch")
    assert ganglion.channels == ("Fp1", "Fp2", "O1", "O2")
    assert ganglion.sampling_rate == 200.0
    unicorn = get_headset_profile("unicorn_8ch")
    assert unicorn.channels == ("Fz", "C3", "Cz", "C4", "Pz", "Oz", "PO7", "PO8")
    assert unicorn.sampling_rate == 250.0
    for profile in profiles:
        assert profile.hardware_validated is False
        payload = profile.to_dict()
        assert payload["hardware_validated"] is False
        assert payload["disclaimer"] == DEFAULT_MONTAGE_DISCLAIMER
    assert "não validado em bancada física" in DEFAULT_MONTAGE_DISCLAIMER


@pytest.mark.parametrize(
    "kwargs",
    [
        {"hardware_validated": "yes"},
        {"disclaimer": "   "},
    ],
)
def test_profile_validates_transparency_metadata(kwargs: dict[str, object]) -> None:
    payload: dict[str, object] = {
        "profile_id": "custom",
        "name": "Custom",
        "manufacturer": "Test",
        "channels": ("C3", "C4"),
        "sampling_rate": 250.0,
    }
    payload.update(kwargs)
    with pytest.raises(HardwareProfileError):
        HeadsetProfile(**payload)  # type: ignore[arg-type]


def test_motor_coverage_table_for_catalog() -> None:
    assert MOTOR_CANONICAL_CHANNELS == RIEMANN_CHANNELS
    assert len(MOTOR_CANONICAL_CHANNELS) == 7

    expected = {
        "openbci_cyton_8": ("partial", ("C3", "C4")),
        "openbci_daisy_16": ("partial", ("C3", "C4", "Cz")),
        "muse_4ch": ("none", ()),
        "emotiv_epoc_14": ("none", ()),
        "neurosity_crown_8": ("partial", ("C3", "C4", "CP3", "CP4")),
        "standard_10_20_22ch": ("partial", ("C3", "C4", "Cz", "FC3", "FC4")),
        "ganglion_4ch": ("none", ()),
        "unicorn_8ch": ("partial", ("C3", "C4", "Cz")),
    }
    for profile in HEADSET_PROFILES:
        coverage = assess_motor_coverage(profile.profile_id)
        assert isinstance(coverage, MotorCoverage)
        status, available = expected[profile.profile_id]
        assert coverage.status == status
        assert coverage.available == available
        assert coverage.compatible is (status != "none")
        assert coverage.coverage_ratio == pytest.approx(len(available) / 7)
        assert len(coverage.available) + len(coverage.missing) == 7
        if status == "none":
            assert coverage.reason == "incompatible_motor_montage"
        else:
            assert coverage.reason is None


def test_motor_coverage_case_insensitive_custom_full_and_invalid() -> None:
    coverage = assess_motor_coverage(["c3", "C4", "cz", "fc3", "FC4", "cp3", "CP4"])
    assert coverage.status == "full"
    assert coverage.compatible is True
    assert coverage.coverage_ratio == pytest.approx(1.0)
    assert coverage.missing == ()
    assert coverage.available == RIEMANN_CHANNELS
    assert coverage.reason is None

    with pytest.raises(HardwareProfileError):
        assess_motor_coverage([])
    with pytest.raises(HardwareProfileError, match="unknown headset"):
        assess_motor_coverage("missing_profile")


def test_motor_mode_routes_partial_and_full_profiles() -> None:
    unicorn = get_headset_profile("unicorn_8ch")
    harmonizer = SignalHarmonizer(unicorn, motor_mode=True, apply_notch=False)
    assert harmonizer.target_channels == ("C3", "C4", "Cz")
    result = harmonizer.harmonize(_random_signal(unicorn))
    assert result.channels == ("C3", "C4", "Cz")
    assert result.metadata["motor_mode"] is True
    assert result.metadata["motor_channels_selected"] == ["C3", "C4", "Cz"]
    assert result.metadata["topographic_warning"] == PARTIAL_WARNING
    assert result.metadata["motor_status"] == "partial"

    full = _custom_profile()
    full_result = SignalHarmonizer(
        full, motor_mode=True, apply_notch=False
    ).harmonize(_random_signal(full))
    assert full_result.channels == RIEMANN_CHANNELS
    assert full_result.metadata["motor_mode"] is True
    assert full_result.metadata["motor_channels_selected"] == list(RIEMANN_CHANNELS)
    assert full_result.metadata["topographic_warning"] is None
    assert full_result.metadata["motor_status"] == "full"


@pytest.mark.parametrize("profile_id", ["ganglion_4ch", "muse_4ch", "emotiv_epoc_14"])
def test_motor_mode_fails_closed_without_motor_channels(profile_id: str) -> None:
    with pytest.raises(HardwareProfileError, match="incompatible_motor_montage"):
        SignalHarmonizer(profile_id, motor_mode=True)


def test_motor_mode_explicit_target_channels_intersection() -> None:
    unicorn = get_headset_profile("unicorn_8ch")
    harmonizer = SignalHarmonizer(
        unicorn,
        motor_mode=True,
        target_channels=["Fz", "C3", "C4"],
        apply_notch=False,
    )
    assert harmonizer.target_channels == ("C3", "C4")
    result = harmonizer.harmonize(_random_signal(unicorn))
    assert result.channels == ("C3", "C4")
    assert result.metadata["topographic_warning"] == PARTIAL_WARNING

    with pytest.raises(HardwareProfileError, match="incompatible_motor_montage"):
        SignalHarmonizer(
            unicorn,
            motor_mode=True,
            target_channels=["Fz", "Pz"],
        )


def test_default_mode_keeps_data_and_adds_topographic_warning() -> None:
    ganglion = get_headset_profile("ganglion_4ch")
    raw = _random_signal(ganglion)
    result = SignalHarmonizer(
        ganglion,
        target_rate=ganglion.sampling_rate,
        mains_freq=60.0,
        apply_notch=False,
    ).harmonize(raw)
    assert result.channels == ganglion.channels
    assert result.shape == raw.shape
    assert np.allclose(result.data, raw)
    assert result.metadata["motor_mode"] is False
    assert result.metadata["motor_status"] == "none"
    assert result.metadata["motor_channels_available"] == []
    assert result.metadata["topographic_warning"] == NONE_WARNING

    unicorn = get_headset_profile("unicorn_8ch")
    partial = SignalHarmonizer(
        unicorn, mains_freq=60.0, apply_notch=False
    ).harmonize(_random_signal(unicorn))
    assert partial.metadata["motor_status"] == "partial"
    assert partial.metadata["topographic_warning"] == PARTIAL_WARNING

    full = _custom_profile()
    full_result = SignalHarmonizer(
        full, mains_freq=60.0, apply_notch=False
    ).harmonize(_random_signal(full))
    assert full_result.metadata["motor_status"] == "full"
    assert full_result.metadata["topographic_warning"] is None


def test_existing_profiles_remain_compatible_in_default_mode() -> None:
    for profile_id in (
        "openbci_cyton_8",
        "openbci_daisy_16",
        "muse_4ch",
        "emotiv_epoc_14",
        "neurosity_crown_8",
        "standard_10_20_22ch",
    ):
        profile = get_headset_profile(profile_id)
        raw = _random_signal(profile, seconds=0.5)
        result = SignalHarmonizer(profile, apply_notch=False).harmonize(raw)
        assert result.profile_id == profile_id
        assert result.channels == profile.channels
        assert "topographic_warning" in result.metadata


class _FakeStreamlit:
    def __init__(self) -> None:
        self.calls: list[tuple[str, tuple[Any, ...], dict[str, Any]]] = []

    def _record(self, name: str, *args: Any, **kwargs: Any) -> None:
        self.calls.append((name, args, kwargs))

    def subheader(self, *a: Any, **k: Any) -> None:
        self._record("subheader", *a, **k)

    def caption(self, *a: Any, **k: Any) -> None:
        self._record("caption", *a, **k)

    def metric(self, *a: Any, **k: Any) -> None:
        self._record("metric", *a, **k)

    def columns(self, spec: Any) -> list[_FakeStreamlit]:
        count = spec if isinstance(spec, int) else len(spec)
        return [self for _ in range(count)]

    def dataframe(self, *a: Any, **k: Any) -> None:
        self._record("dataframe", *a, **k)

    def divider(self, *a: Any, **k: Any) -> None:
        self._record("divider", *a, **k)

    def selectbox(self, _label: str, options: list[Any], *_a: Any, **_k: Any) -> Any:
        return options[0]

    def warning(self, *a: Any, **k: Any) -> None:
        self._record("warning", *a, **k)

    def code(self, *a: Any, **k: Any) -> None:
        self._record("code", *a, **k)

    def json(self, *a: Any, **k: Any) -> None:
        self._record("json", *a, **k)

    def text(self) -> str:
        return " ".join(str(args) for _, args, _ in self.calls)


def test_reach_tab_shows_montage_disclaimer_and_topographic_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake = _FakeStreamlit()
    monkeypatch.setattr(research_lab, "st", fake)
    research_lab.render_reach_tab()
    rendered = fake.text()
    assert WARNING_LABEL in rendered.lower()
    assert "ganglion_4ch" in rendered
    assert "unicorn_8ch" in rendered
    tables = [args[0] for name, args, _ in fake.calls if name == "dataframe"]
    assert tables
    columns = list(tables[0].columns)
    assert "hardware_validated" in columns
    assert "disclaimer" in columns
    warnings = [str(args) for name, args, _ in fake.calls if name == "warning"]
    assert any("motores" in text for text in warnings)
