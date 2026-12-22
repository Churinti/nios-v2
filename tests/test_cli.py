"""Tests for the complete NIOS CLI (v2.7)."""

from __future__ import annotations

import json
import tomllib
from pathlib import Path

import pytest

import nios
from nios.cli import main
from nios.flight_recorder import SessionRecorder
from nios.security import TamperEvidentAuditLog
from nios.security.vault import NeuralVault

EXPECTED_DIRS = ("data/memory", "data/marketplace", "models", "logs")
ITERATIONS = 1000
PASSWORD = "replay-secret"  # noqa: S105 - test fixture, not a real credential
FRAMES = 3
MIN_ACCURACY = 0.5
AUDIT_RECORDS = 2
SERVE_FRAMES = 3
MIN_DEVICE_PROFILES = 6
EXIT_USAGE = 2


def _payload(capsys: pytest.CaptureFixture[str]) -> dict[str, object]:
    output = capsys.readouterr().out
    return json.loads(output)


def test_version_flag(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])
    assert exit_info.value.code == 0
    assert f"NIOS v{nios.__version__}" in capsys.readouterr().out


def test_init_creates_directories(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(tmp_path)
    assert main(["--init"]) == 0
    for directory in EXPECTED_DIRS:
        assert (tmp_path / directory).is_dir()
    assert "initialized" in capsys.readouterr().out


def test_without_arguments_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    assert main([]) == 0
    assert "usage" in capsys.readouterr().out.lower()


def test_console_script_is_registered() -> None:
    pyproject = tomllib.loads(Path("pyproject.toml").read_text(encoding="utf-8"))
    assert pyproject["project"]["scripts"]["nios"] == "nios.cli:main"


def test_doctor_json_and_text(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["doctor", "--json"])
    report = _payload(capsys)
    assert exit_code == 0
    assert report["version"] == nios.__version__
    assert isinstance(report["checks"], list)
    assert "onnx_model" in {check["check"] for check in report["checks"]}

    assert main(["doctor"]) == 0
    output = capsys.readouterr().out
    assert "doctor" in output
    assert "onnx_model" in output


def test_benchmark_json_and_text(capsys: pytest.CaptureFixture[str]) -> None:
    exit_code = main(["benchmark", "--json"])
    report = _payload(capsys)
    assert exit_code == 0
    assert report["ok"] is True
    assert report["motor_imagery"]["accuracy"] >= MIN_ACCURACY
    assert report["ssvep"]["accuracy"] >= MIN_ACCURACY
    assert report["p300"]["accuracy"] >= MIN_ACCURACY

    assert main(["benchmark"]) == 0
    assert "synthetic benchmark" in capsys.readouterr().out


def test_app_init_and_validate_roundtrip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    package = tmp_path / "my_app"
    exit_code = main(
        ["app", "init", str(package), "--module-id", "my_app", "--name", "My App", "--json"]
    )
    payload = _payload(capsys)
    assert exit_code == 0
    assert Path(payload["created"]) == package
    assert (package / "manifest.json").is_file()

    assert main(["app", "validate", str(package), "--json"]) == 0
    validation = _payload(capsys)
    assert validation["ok"] is True
    assert validation["module_id"] == "my_app"
    assert validation["checksum"]

    assert main(["app", "validate", str(package)]) == 0
    assert "valid" in capsys.readouterr().out


def test_app_init_refuses_non_empty_directory_without_force(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    package = tmp_path / "taken"
    package.mkdir()
    (package / "keep.txt").write_text("x", encoding="utf-8")
    assert main(["app", "init", str(package)]) == 1
    assert "could not scaffold" in capsys.readouterr().err

    assert main(["app", "init", str(package), "--force"]) == 0
    assert (package / "manifest.json").is_file()


def test_app_validate_reports_missing_package(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["app", "validate", str(tmp_path / "missing"), "--json"]) == 1
    payload = _payload(capsys)
    assert payload["ok"] is False
    assert payload["errors"]


def test_audit_verify_valid_and_tampered(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    log = TamperEvidentAuditLog()
    log.record_consent("u1", "read_only")
    log.record_calibration("u1", channels=8)
    path = log.save(tmp_path / "audit.jsonl")

    assert main(["audit", "verify", str(path), "--json"]) == 0
    payload = _payload(capsys)
    assert payload["valid"] is True
    assert payload["records"] == AUDIT_RECORDS

    lines = path.read_text(encoding="utf-8").splitlines()
    record = json.loads(lines[0])
    record["payload"]["consent"] = "full"
    lines[0] = json.dumps(record)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    assert main(["audit", "verify", str(path), "--json"]) == 1
    tampered = _payload(capsys)
    assert tampered["valid"] is False
    assert tampered["broken_at"] == 0

    assert main(["audit", "verify", str(path)]) == 1
    assert "TAMPERED" in capsys.readouterr().out

    assert main(["audit", "verify", str(tmp_path / "missing.jsonl")]) == 1
    assert "could not read" in capsys.readouterr().err


def _recording(path: Path, *, password: str | None = None) -> Path:
    recorder = SessionRecorder(password=password, vault=NeuralVault(iterations=ITERATIONS))
    recorder.start({"device": "cli-test"})
    for index in range(FRAMES):
        recorder.record_frame(
            [float(index)] * 4,
            "left_hand" if index % 2 == 0 else "right_hand",
            confidence=0.8,
            artifact_gate=index == 0,
            timestamp=recorder._started_at + float(index) / 250.0,
        )
    recording = recorder.stop()
    recording.save(path, password=password)
    return path


def test_replay_reports_session_summary(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    path = _recording(tmp_path / "session.json")
    assert main(["replay", str(path), "--json"]) == 0
    payload = _payload(capsys)
    assert payload["frames"] == FRAMES
    assert payload["intents"] == {"left_hand": 2, "right_hand": 1}
    assert payload["artifact_gate_frames"] == 1

    assert main(["replay", str(path)]) == 0
    output = capsys.readouterr().out
    assert "session" in output
    assert "left_hand" in output


def test_replay_opens_encrypted_recordings(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    path = _recording(tmp_path / "session.enc", password=PASSWORD)
    assert main(["replay", str(path)]) == 1
    assert "could not read" in capsys.readouterr().err

    assert main(["replay", str(path), "--password", PASSWORD, "--json"]) == 0
    assert _payload(capsys)["frames"] == FRAMES


def test_replay_rejects_missing_files(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["replay", str(tmp_path / "missing.json")]) == 1
    assert "could not read" in capsys.readouterr().err


def test_serve_frames_publishes_and_exits(capsys: pytest.CaptureFixture[str]) -> None:
    frames = SERVE_FRAMES
    assert main(["serve", "--port", "0", "--frames", str(frames), "--json"]) == 0
    payload = _payload(capsys)
    assert payload["published"] == frames
    assert payload["port"] > 0
    assert len(payload["packets"]) == frames
    assert payload["packets"][0]["metadata"]["synthetic"] is True


def test_serve_frames_text_output(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["serve", "--port", "0", "--frames", "2"]) == 0
    output = capsys.readouterr().out
    assert "NIOS bridge on" in output
    assert "published 2 packets" in output


@pytest.mark.parametrize(
    "args",
    [
        ["serve", "--port", "70000", "--frames", "1"],
        ["serve", "--port", "0", "--frames", "-1"],
        ["serve", "--port", "0", "--token", "short"],
    ],
)
def test_serve_rejects_invalid_configuration(
    args: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(args) == 1
    assert "error:" in capsys.readouterr().err


def test_devices_json_and_text(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["devices", "--json"]) == 0
    payload = _payload(capsys)
    assert payload["count"] == len(payload["profiles"])
    assert payload["count"] >= MIN_DEVICE_PROFILES
    assert {"openbci_cyton_8", "muse_4ch", "ganglion_4ch", "unicorn_8ch"} <= {
        profile["profile_id"] for profile in payload["profiles"]
    }
    for profile in payload["profiles"]:
        assert profile["hardware_validated"] is False
        assert profile["disclaimer"]

    assert main(["devices"]) == 0
    output = capsys.readouterr().out
    assert "supported headsets" in output
    assert "openbci_cyton_8" in output


def test_export_bids_command(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    source = _recording(tmp_path / "session.json")
    output = tmp_path / "bids"
    exit_code = main(
        [
            "export-bids",
            str(source),
            str(output),
            "--subject",
            "07",
            "--session",
            "02",
            "--task",
            "motor",
            "--json",
        ]
    )
    payload = _payload(capsys)
    assert exit_code == 0
    assert payload["subject"] == "07"
    assert payload["session"] == "02"
    assert payload["task"] == "motor"
    assert payload["frames"] == FRAMES
    assert (output / "dataset_description.json").is_file()
    assert Path(payload["eeg_file"]).is_file()

    assert main(["export-bids", str(source), str(tmp_path / "bids2")]) == 0
    assert "BIDS export" in capsys.readouterr().out


def test_export_bids_command_errors(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["export-bids", str(tmp_path / "missing.json"), str(tmp_path / "out")]) == 1
    assert "could not export BIDS" in capsys.readouterr().err


def test_sdk_gen_json_and_text(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    output = tmp_path / "sdk"
    exit_code = main(
        ["sdk-gen", "--target", "typescript", "--output", str(output), "--json"]
    )
    payload = _payload(capsys)
    assert exit_code == 0
    assert payload["target"] == "typescript"
    assert "NiosBridgeClient.ts" in payload["files"]
    assert payload["written"]
    assert (output / "NiosBridgeClient.ts").is_file()

    assert main(["sdk-gen", "--target", "python"]) == 0
    text = capsys.readouterr().out
    assert "class NiosBridgeClient" in text
    assert "nios_bridge_client.py" in text


def test_sdk_gen_rejects_unknown_target(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["sdk-gen", "--target", "rust"])
    assert exit_info.value.code == EXIT_USAGE
