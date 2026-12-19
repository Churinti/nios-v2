"""Cobertura do worker do sandbox: protocolo JSON e formatos de retorno."""

from __future__ import annotations

import io
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from nios.marketplace import _sandbox_worker as worker

MODULE_SOURCE = '''
from types import SimpleNamespace


def as_str(packet, user_id):
    return "ok-string"


def as_dict(packet, user_id):
    return {"content": "ok-dict", "confidence": 0.9}


def as_object(packet, user_id):
    return SimpleNamespace(content="ok-object", confidence=0.7)


def as_number(packet, user_id):
    return 42


def broken(packet, user_id):
    raise ValueError("falhou")
'''


@pytest.fixture()
def module_file(tmp_path: Path) -> str:
    path = tmp_path / "sample_module.py"
    path.write_text(MODULE_SOURCE, encoding="utf-8")
    return str(path)


def _request(module_file: str, function: str) -> dict[str, Any]:
    return {
        "module_file": module_file,
        "module_name": "sample_module",
        "function": function,
        "packet": {"intent": "test"},
        "user_id": "u1",
    }


def test_run_accepts_string_result(module_file: str) -> None:
    result = worker.run(_request(module_file, "as_str"))
    assert result == {"ok": True, "content": "ok-string", "confidence": 0.5}


def test_run_accepts_dict_result(module_file: str) -> None:
    result = worker.run(_request(module_file, "as_dict"))
    assert result["content"] == "ok-dict"
    assert result["confidence"] == pytest.approx(0.9)


def test_run_accepts_object_with_content(module_file: str) -> None:
    result = worker.run(_request(module_file, "as_object"))
    assert result["content"] == "ok-object"
    assert result["confidence"] == pytest.approx(0.7)


def test_run_falls_back_to_stringified_result(module_file: str) -> None:
    result = worker.run(_request(module_file, "as_number"))
    assert result["content"] == "42"
    assert result["confidence"] == pytest.approx(0.5)


def test_run_propagates_module_errors(module_file: str) -> None:
    with pytest.raises(ValueError, match="falhou"):
        worker.run(_request(module_file, "broken"))


def test_missing_function_raises(module_file: str) -> None:
    with pytest.raises(AttributeError, match="not found"):
        worker.run(_request(module_file, "missing"))


def test_spec_failure_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        worker.importlib.util, "spec_from_file_location", lambda *_a: None
    )
    with pytest.raises(ImportError, match="could not load"):
        worker._load_function("x.py", "x", "f")


def test_main_writes_json_protocol(
    module_file: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    request = _request(module_file, "as_str")
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(request)))
    worker.main()
    payload = json.loads(capsys.readouterr().out)
    assert payload == {"ok": True, "content": "ok-string", "confidence": 0.5}


def test_main_reports_child_failure(
    module_file: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    request = _request(module_file, "broken")
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(request)))
    worker.main()
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert "ValueError" in payload["error"]


def test_main_handles_empty_stdin(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    worker.main()
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert "KeyError" in payload["error"]


def test_main_restrictions_block_os_remove(
    module_file: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # reuse a module that calls os.remove
    path = Path(module_file)
    path.write_text(
        'def handle(packet, user_id):\n'
        '    import os\n'
        '    os.remove("nope")\n'
        '    return "deleted"\n',
        encoding="utf-8",
    )
    request = _request(str(path), "handle")
    request["restricted"] = True
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(request)))
    worker.main()
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert "blocked" in payload["error"].lower()


def test_main_restrictions_block_open_outside_cwd(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    if os.name == "nt":
        outside_path = r"C:\\Windows\\win.ini"
    else:
        outside_path = "/etc/hostname"
    src = tmp_path / "m.py"
    src.write_text(
        f'def handle(packet, user_id):\n'
        f'    open(r"{outside_path}")\n'
        f'    return "ok"\n',
        encoding="utf-8",
    )
    request = {
        "module_file": str(src),
        "module_name": "m",
        "function": "handle",
        "packet": {"intent": "test"},
        "user_id": "u1",
        "restricted": True,
        "limits": {},
    }
    monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(request)))
    worker.main()
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert "blocked" in payload["error"].lower()