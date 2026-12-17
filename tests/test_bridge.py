"""Tests for the external Neural Bridge (packets, HTTP server and client)."""

from __future__ import annotations

import json
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from nios.bridge import (
    BridgeClientError,
    BridgeError,
    BridgePacket,
    NeuralBridgeClient,
    NeuralBridgeServer,
    generate_client_sdk,
    synthetic_packets,
)
from nios.security import TamperEvidentAuditLog

TOKEN = "bridge-secret"
SHORT_TOKEN = "short"
STREAM_SETTLE_SECONDS = 0.3
CLIENT_TIMEOUT = 5.0
EXPECTED_PACKETS = 3
SYNTHETIC_COUNT = 4
WAIT_SECONDS = 5.0


def _packet(sequence_id: int = 1) -> BridgePacket:
    return BridgePacket(
        sequence_id=sequence_id,
        timestamp=1_700_000_000.0 + sequence_id,
        modality="motor",
        intent="left_hand",
        confidence=0.9,
        probabilities={"left_hand": 0.9, "right_hand": 0.1},
        artifact_gate=False,
        metadata={"source": "test"},
    )


@pytest.fixture()
def server() -> Iterator[NeuralBridgeServer]:
    bridge = NeuralBridgeServer(port=0)
    bridge.start()
    yield bridge
    bridge.stop()


@pytest.fixture()
def client(server: NeuralBridgeServer) -> NeuralBridgeClient:
    return NeuralBridgeClient(server.url, timeout=CLIENT_TIMEOUT)


def test_packet_roundtrip_is_lossless() -> None:
    packet = _packet()
    payload = packet.to_dict()
    assert packet.to_json() == json.dumps(payload, ensure_ascii=False, sort_keys=True)
    assert BridgePacket.from_dict(payload) == packet


@pytest.mark.parametrize(
    "overrides",
    [
        {"sequence_id": -1},
        {"modality": "  "},
        {"intent": ""},
        {"confidence": 1.5},
        {"confidence": -0.1},
        {"probabilities": {"left": -0.2}},
    ],
)
def test_packet_validates_fields(overrides: dict[str, Any]) -> None:
    payload = {
        "sequence_id": 1,
        "timestamp": 1.0,
        "modality": "motor",
        "intent": "left_hand",
        "confidence": 0.5,
        "probabilities": {"left_hand": 1.0},
        "artifact_gate": False,
        "metadata": {},
    }
    payload.update(overrides)
    with pytest.raises(BridgeError):
        BridgePacket(**payload)


def test_packet_from_dict_validates_shape_and_required_keys() -> None:
    with pytest.raises(BridgeError, match="JSON object"):
        BridgePacket.from_dict([1, 2])  # type: ignore[arg-type]
    with pytest.raises(BridgeError, match="missing"):
        BridgePacket.from_dict({"sequence_id": 1})
    payload = _packet().to_dict()
    payload["probabilities"] = [1.0]
    with pytest.raises(BridgeError, match="JSON objects"):
        BridgePacket.from_dict(payload)


def test_synthetic_packets_are_deterministic_and_cycle_modalities() -> None:
    packets = synthetic_packets(SYNTHETIC_COUNT)
    assert [packet.sequence_id for packet in packets] == list(range(SYNTHETIC_COUNT))
    assert [packet.modality for packet in packets] == ["motor", "ssvep", "erp", "motor"]
    assert packets == synthetic_packets(SYNTHETIC_COUNT)
    assert packets[0].metadata["synthetic"] is True
    assert packets[0].probabilities["left_hand"] == pytest.approx(0.85)
    assert sum(packets[0].probabilities.values()) == pytest.approx(1.0)


def test_synthetic_packets_validate_arguments() -> None:
    with pytest.raises(BridgeError, match="count"):
        synthetic_packets(-1)
    with pytest.raises(BridgeError, match="interval"):
        synthetic_packets(1, interval=-0.1)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"port": 70000},
        {"port": -1},
        {"history_size": 0},
        {"token": SHORT_TOKEN},
    ],
)
def test_server_validates_configuration(kwargs: dict[str, Any]) -> None:
    with pytest.raises(BridgeError):
        NeuralBridgeServer(**kwargs)


def test_server_lifecycle_and_health(server: NeuralBridgeServer) -> None:
    health = server.health()
    assert health["status"] == "ok"
    assert health["running"] is True
    assert health["packets"] == 0
    assert health["authenticated"] is False
    assert server.port > 0
    assert server.url == f"http://127.0.0.1:{server.port}"

    with pytest.raises(RuntimeError, match="already running"):
        server.start()
    server.stop()
    assert server.running is False
    server.stop()


def test_publish_latest_and_history(server: NeuralBridgeServer) -> None:
    assert server.latest() is None
    for index in range(EXPECTED_PACKETS):
        server.publish(_packet(index))
    assert server.latest() is not None
    assert server.latest().sequence_id == EXPECTED_PACKETS - 1
    assert [packet.sequence_id for packet in server.history()] == [0, 1, 2]
    assert [packet.sequence_id for packet in server.history(2)] == [1, 2]
    with pytest.raises(BridgeError, match="BridgePacket"):
        server.publish([1, 2])  # type: ignore[arg-type]


def test_publish_records_the_audit_chain() -> None:
    audit = TamperEvidentAuditLog()
    bridge = NeuralBridgeServer(port=0, audit_log=audit)
    bridge.start()
    try:
        bridge.publish(_packet(7))
    finally:
        bridge.stop()
    assert len(audit) == 1
    assert audit.entries[0].event_type == "bridge_packet"
    assert audit.entries[0].payload["sequence_id"] == 7
    assert audit.verify_chain().valid is True


def test_health_route_is_public(client: NeuralBridgeClient) -> None:
    health = client.health()
    assert health["status"] == "ok"
    assert health["version"]
    assert health["latest"] is None


def test_client_latest_and_history(client: NeuralBridgeClient) -> None:
    assert client.latest() is None
    for index in range(EXPECTED_PACKETS):
        client.publish(_packet(index))
    latest = client.latest()
    assert latest is not None and latest.sequence_id == EXPECTED_PACKETS - 1
    assert [packet.intent for packet in client.history(2)] == ["left_hand", "left_hand"]
    with pytest.raises(BridgeError, match="limit"):
        client.history(0)


def test_http_publish_and_validation_errors(client: NeuralBridgeClient) -> None:
    published = client.publish(_packet(3))
    assert published.sequence_id == 3

    with pytest.raises(HTTPError) as invalid_json:
        urlopen(
            Request(f"{client.base_url}/publish", data=b"{oops", method="POST"),
            timeout=CLIENT_TIMEOUT,
        )
    assert invalid_json.value.code == 400
    with pytest.raises(HTTPError) as empty:
        urlopen(
            Request(f"{client.base_url}/publish", data=b"", method="POST"),
            timeout=CLIENT_TIMEOUT,
        )
    assert empty.value.code == 400
    with pytest.raises(HTTPError) as missing_field:
        urlopen(
            Request(
                f"{client.base_url}/publish",
                data=json.dumps({"sequence_id": 1}).encode(),
                method="POST",
            ),
            timeout=CLIENT_TIMEOUT,
        )
    assert missing_field.value.code == 400
    with pytest.raises(HTTPError) as unknown:
        urlopen(Request(f"{client.base_url}/nope"), timeout=CLIENT_TIMEOUT)
    assert unknown.value.code == 404


def test_invalid_history_limits_and_unknown_routes(client: NeuralBridgeClient) -> None:
    for path in ("/history?limit=abc", "/history?limit=0"):
        with pytest.raises(HTTPError) as error:
            urlopen(f"{client.base_url}{path}", timeout=CLIENT_TIMEOUT)
        assert error.value.code == 400
    with pytest.raises(HTTPError) as error:
        urlopen(f"{client.base_url}/other", timeout=CLIENT_TIMEOUT)
    assert error.value.code == 404


def test_token_authentication_accepts_header_and_bearer() -> None:
    bridge = NeuralBridgeServer(port=0, token=TOKEN)
    bridge.start()
    try:
        with pytest.raises(HTTPError) as unauthorized:
            urlopen(f"{bridge.url}/latest", timeout=CLIENT_TIMEOUT)
        assert unauthorized.value.code == 401

        with pytest.raises(HTTPError) as wrong:
            urlopen(
                Request(f"{bridge.url}/latest", headers={"X-NIOS-Token": "wrong-token"}),
                timeout=CLIENT_TIMEOUT,
            )
        assert wrong.value.code == 401

        request = Request(
            f"{bridge.url}/latest",
            headers={"Authorization": f"Bearer {TOKEN}"},
        )
        with pytest.raises(HTTPError) as not_found:
            urlopen(request, timeout=CLIENT_TIMEOUT)
        assert not_found.value.code == 404

        authenticated = NeuralBridgeClient(bridge.url, token=TOKEN)
        assert authenticated.latest() is None
        assert authenticated.health()["authenticated"] is True
    finally:
        bridge.stop()


def test_client_reports_unreachable_server() -> None:
    client = NeuralBridgeClient("http://127.0.0.1:1", timeout=0.2)
    with pytest.raises(BridgeClientError, match="unreachable"):
        client.health()


def test_ndjson_stream_emits_new_packets(server: NeuralBridgeServer) -> None:
    response = urlopen(f"{server.url}/stream", timeout=CLIENT_TIMEOUT)
    try:
        time.sleep(STREAM_SETTLE_SECONDS)
        server.publish(_packet(9))
        line = response.readline()
        payload = json.loads(line.decode("utf-8"))
        assert payload["sequence_id"] == 9
        assert payload["intent"] == "left_hand"
    finally:
        response.close()


def test_client_stream_consumes_events(server: NeuralBridgeServer) -> None:
    client = NeuralBridgeClient(server.url, timeout=CLIENT_TIMEOUT)
    received: list[int] = []

    def _consume() -> None:
        for packet in client.stream(limit=2):
            received.append(packet.sequence_id)

    thread = threading.Thread(target=_consume, daemon=True)
    thread.start()
    time.sleep(STREAM_SETTLE_SECONDS)
    for index in range(2):
        server.publish(_packet(index + 1))
    thread.join(timeout=WAIT_SECONDS)
    assert not thread.is_alive()
    assert received == [1, 2]


def test_server_context_manager_stops_on_exit() -> None:
    with NeuralBridgeServer(port=0) as bridge:
        assert bridge.running is True
        bridge.publish(_packet())
        assert bridge.latest() is not None
    assert bridge.running is False


def test_openapi_route_is_public_and_valid(server: NeuralBridgeServer) -> None:
    response = urlopen(f"{server.url}/openapi.json", timeout=CLIENT_TIMEOUT)
    schema = json.loads(response.read().decode("utf-8"))
    assert schema["openapi"] == "3.1.0"
    assert schema["info"]["version"]
    assert set(schema["paths"]) == {
        "/health",
        "/latest",
        "/history",
        "/stream",
        "/openapi.json",
        "/publish",
    }
    assert schema["paths"]["/publish"]["post"]["requestBody"]["required"] is True
    assert schema["components"]["schemas"]["BridgePacket"]["required"]
    assert schema["servers"][0]["url"] == server.url


def test_openapi_route_ignores_token() -> None:
    bridge = NeuralBridgeServer(port=0, token=TOKEN)
    bridge.start()
    try:
        response = urlopen(f"{bridge.url}/openapi.json", timeout=CLIENT_TIMEOUT)
        assert response.status == 200
        assert bridge.openapi()["openapi"] == "3.1.0"
    finally:
        bridge.stop()


def test_client_fetches_openapi(client: NeuralBridgeClient) -> None:
    schema = client.openapi()
    assert schema["info"]["title"] == "NIOS External Neural Bridge"
    assert "/latest" in schema["paths"]


@pytest.mark.parametrize(
    "target,filename,marker",
    [
        ("typescript", "NiosBridgeClient.ts", "export class NiosBridgeClient"),
        ("csharp", "NiosBridgeClient.cs", "public sealed class NiosBridgeClient"),
        ("python", "nios_bridge_client.py", "class NiosBridgeClient"),
    ],
)
def test_generate_client_sdk_targets(target: str, filename: str, marker: str) -> None:
    bundle = generate_client_sdk(target, base_url="http://127.0.0.1:9000/")
    assert bundle.target == target
    assert bundle.base_url == "http://127.0.0.1:9000"
    assert list(bundle.files) == [filename]
    content = bundle.files[filename]
    assert marker in content
    assert "http://127.0.0.1:9000" in content
    if target == "python":
        compile(content, filename, "exec")
    payload = bundle.to_dict()
    assert payload["target"] == target


def test_generate_client_sdk_writes_files(tmp_path: Path) -> None:
    bundle = generate_client_sdk("python")
    root = bundle.write(tmp_path / "sdk")
    written = root / "nios_bridge_client.py"
    assert written.is_file()
    assert written.read_text(encoding="utf-8") == bundle.files["nios_bridge_client.py"]


def test_generate_client_sdk_rejects_invalid_target() -> None:
    with pytest.raises(BridgeError, match="target"):
        generate_client_sdk("rust")
    with pytest.raises(BridgeError, match="base_url"):
        generate_client_sdk("python", base_url="  ")
