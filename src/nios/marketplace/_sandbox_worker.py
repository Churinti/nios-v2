"""Sandbox worker: executes a third-party module inside an isolated process.

Reads one JSON request from stdin and writes one JSON response to stdout.
Anything the module itself prints is redirected to stderr so it cannot corrupt
the protocol.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from typing import Any

from nios.marketplace.sandbox import dict_to_packet


def _load_function(module_file: str, module_name: str, function_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, module_file)
    if spec is None or spec.loader is None:
        msg = f"could not load module file {module_file}"
        raise ImportError(msg)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    func = getattr(module, function_name, None)
    if func is None:
        msg = f"function {function_name} not found in {module_name}"
        raise AttributeError(msg)
    return func


def run(request: dict[str, Any]) -> dict[str, Any]:
    func = _load_function(
        request["module_file"], request["module_name"], request["function"]
    )
    packet = dict_to_packet(request.get("packet", {}))
    result = func(packet, request.get("user_id", ""))
    if isinstance(result, str):
        return {"ok": True, "content": result, "confidence": 0.5}
    if isinstance(result, dict):
        return {
            "ok": True,
            "content": str(result.get("content", "")),
            "confidence": float(result.get("confidence", 0.5)),
        }
    content = getattr(result, "content", None)
    if content is not None:
        return {
            "ok": True,
            "content": str(content),
            "confidence": float(getattr(result, "confidence", 0.5)),
        }
    return {"ok": True, "content": str(result), "confidence": 0.5}


def main() -> None:
    protocol_out = sys.stdout
    sys.stdout = sys.stderr  # module prints must not corrupt the protocol
    try:
        raw = sys.stdin.read()
        request = json.loads(raw) if raw.strip() else {}
        payload = run(request)
    except BaseException as exc:  # report every child failure back to the parent
        payload = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    protocol_out.write(json.dumps(payload))
    protocol_out.flush()


if __name__ == "__main__":
    main()
