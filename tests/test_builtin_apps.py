# ruff: noqa
"""Integration tests for the three official Neural Apps (v2.4)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from nios.marketplace import builtin_apps as apps
from nios.marketplace.builtin_apps.focus_guard import focus_guard
from nios.marketplace.builtin_apps.intent_commander import intent_commander
from nios.marketplace.builtin_apps.mind_speller import mind_speller
from nios.marketplace.manager import MarketplaceManager
from nios.marketplace.registry import ModuleRegistry
from nios.types import CognitiveDomain, CognitivePacket, ConsentLevel


class _Packet:
    def __init__(self, intent="", context=None):
        self.intent = intent
        self.context = context or {}
        self.metadata = {}


def _manager(tmp_path: Path) -> MarketplaceManager:
    registry = ModuleRegistry(str(tmp_path / "registry.json"))
    return MarketplaceManager(registry, modules_path=str(tmp_path / "modules"))


def _packet(context, consent=ConsentLevel.READ_ONLY) -> CognitivePacket:
    return CognitivePacket(
        intent="test",
        context=context,
        domain=CognitiveDomain.MARKETPLACE,
        consent_level=consent,
    )


def test_builtin_catalog_and_manifests() -> None:
    assert apps.BUILTIN_APP_IDS == ("mind_speller", "focus_guard", "intent_commander")
    manifests = apps.builtin_app_manifests()
    assert set(manifests) == set(apps.BUILTIN_APP_IDS)
    assert all(m.author for m in manifests.values())
    assert apps.builtin_app_source("mind_speller").is_dir()
    with pytest.raises(KeyError):
        apps.builtin_app_source("nope")
    assert set(apps.validate_builtin_apps()) == set(apps.BUILTIN_APP_IDS)
    assert all(v.ok for v in apps.validate_builtin_apps().values())


def test_official_apps_install_and_run_in_sandbox(tmp_path: Path) -> None:
    manager = _manager(tmp_path)
    installed = apps.install_builtin_apps(manager)
    assert installed == {module_id: True for module_id in apps.BUILTIN_APP_IDS}

    cases = {
        "mind_speller": {"intent": "right_hand", "position": 0, "select": "true"},
        "focus_guard": {"bands": {"alpha": 1.0, "beta": 2.0, "theta": 0.5}},
        "intent_commander": {"intent": "feet"},
    }
    for module_id, context in cases.items():
        response = manager.execute_module(module_id, _packet(context), user_id="u1")
        assert response.confidence > 0
        payload = json.loads(response.content)
        assert payload["user_id"] == "u1"
        assert response.metadata["sandbox"] == "subprocess"


def test_mind_speller_navigation_and_artifact_block() -> None:
    payload = json.loads(mind_speller.handle(_Packet(context={"intent": "right_hand"}))["content"])
    assert payload["char"] == "B"
    assert payload["position"] == 1
    payload = json.loads(
        mind_speller.handle(
            _Packet(context={"intent": "feet", "position": 0, "artifact_gate": True})
        )["content"]
    )
    assert payload["blocked"] is True
    assert payload["char"] == "A"


def test_mind_speller_select_and_default_intent() -> None:
    payload = json.loads(
        mind_speller.handle(_Packet(intent="tongue", context={"select": "yes"}))["content"]
    )
    assert payload["row"] == 1
    assert payload["selected"] is True


def test_focus_guard_ratios_and_raw_window() -> None:
    payload = json.loads(
        focus_guard.handle(_Packet(context={"bands": {"alpha": 1.0, "beta": 2.0, "theta": 0.5}}))["content"]
    )
    assert payload["beta_theta"] == pytest.approx(4.0)
    assert payload["engagement"] == pytest.approx(2.0 / 1.5)
    assert payload["fatigued"] is False

    rng = np.random.default_rng(0)
    raw = rng.normal(size=(4, 128)).tolist()
    payload = json.loads(
        focus_guard.handle(_Packet(context={"window": raw, "sample_rate": 250.0}))["content"]
    )
    assert payload["state"] in {"focused", "fatigued"}


def test_focus_guard_fatigue_and_empty_input() -> None:
    payload = json.loads(
        focus_guard.handle(_Packet(context={"bands": {"alpha": 2.0, "beta": 0.2, "theta": 2.0}}))["content"]
    )
    assert payload["fatigued"] is True
    payload = json.loads(focus_guard.handle(_Packet())["content"])
    assert payload["beta_theta"] == 0.0


def test_intent_commander_actions_and_block() -> None:
    for intent, action in intent_commander.ACTIONS.items():
        payload = json.loads(
            intent_commander.handle(_Packet(context={"intent": intent}))["content"]
        )
        assert payload["action"] == action
        assert payload["executed"] is True
    blocked = json.loads(
        intent_commander.handle(
            _Packet(context={"intent": "feet", "artifact_gate": True})
        )["content"]
    )
    assert blocked["blocked"] is True
    assert blocked["executed"] is False
    assert blocked["reason"] == "artifact_gate"


def test_intent_commander_noop() -> None:
    payload = json.loads(intent_commander.handle(_Packet(context={}))["content"])
    assert payload["action"] == "noop"
    assert payload["executed"] is False


def test_builtin_modules_and_validation_alias() -> None:
    modules = apps.builtin_app_modules()
    assert len(modules) == 3
    assert apps.builtin_app_manifest("focus_guard").module_id == "focus_guard"
    assert apps.install_all is apps.install_builtin_apps
    assert apps.builtin_app_paths("mind_speller") == apps.builtin_app_source("mind_speller")

def test_builtin_app_classes_and_getter() -> None:
    app = apps.get_builtin_app("mind_speller")
    assert isinstance(app, apps.MindSpellerApp)
    payload = json.loads(app.handle(_Packet(context={"intent": "right_hand"}))["content"])
    assert payload["char"] == "B"
    assert apps.BUILTIN_APP_CLASSES["focus_guard"] is apps.FocusGuardApp
    assert isinstance(apps.IntentCommanderApp(), apps.IntentCommanderApp)
    with pytest.raises(KeyError):
        apps.get_builtin_app("missing")
