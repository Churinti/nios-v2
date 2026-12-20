"""External Neural Bridge: JSON packets over local HTTP (v2.7).

Unity, web pages, robots and IoT gateways need a transport that is not a Python
import. ``NeuralBridgeServer`` exposes the latest decoding decisions over HTTP
on loopback:

* ``GET /health`` — liveness, version and counters (always public);
* ``GET /latest`` — the most recent packet (404 before the first one);
* ``GET /history?limit=N`` — chronological backlog;
* ``GET /stream`` — NDJSON stream of new packets (works as an SSE-style feed);
* ``GET /openapi.json`` — OpenAPI 3.1 contract of every route (public);
* ``POST /publish`` — external engines push their own packets.

``generate_client_sdk`` renders TypeScript, C# or Python clients from that
contract, so Unity, web and .NET engines can talk to the bridge without
hand-writing transport code.

Authentication is optional: when a token is configured, every route except
``/health`` requires ``X-NIOS-Token`` or ``Authorization: Bearer <token>``.
Packets can optionally be appended to a ``TamperEvidentAuditLog``.

The server binds ``127.0.0.1`` by default and accepts ``port=0`` so tests can
run in parallel without colliding.
"""

from __future__ import annotations

import hmac
import json
import queue
import threading
import time
from collections import deque
from collections.abc import Iterator
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Literal, cast
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs, urlparse
from urllib.request import Request, urlopen

from nios.security.audit_chain import TamperEvidentAuditLog

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765
DEFAULT_HISTORY_SIZE = 256
DEFAULT_HISTORY_LIMIT = 20
MAX_BODY_BYTES = 1_000_000
MAX_PORT = 65535
STREAM_POLL_SECONDS = 0.25
SYNTHETIC_BASE_TIMESTAMP = 1_700_000_000.0
SYNTHETIC_INTERVAL = 0.004
SYNTHETIC_INTENTS: tuple[str, ...] = ("left_hand", "right_hand", "feet", "tongue")
SYNTHETIC_MODALITIES: tuple[str, ...] = ("motor", "ssvep", "erp")
MIN_TOKEN_LENGTH = 8
OPENAPI_VERSION = "3.1.0"
SDK_TARGETS: tuple[str, ...] = ("typescript", "csharp", "python")


class BridgeError(ValueError):
    """Invalid bridge configuration, packet or request."""


class BridgeClientError(RuntimeError):
    """The bridge rejected a request or is unreachable."""


@dataclass(frozen=True)
class BridgePacket:
    """One decoding decision in the external bridge JSON format."""

    sequence_id: int
    timestamp: float
    modality: str
    intent: str
    confidence: float
    probabilities: dict[str, float] = field(default_factory=dict)
    artifact_gate: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)
    model_version: str | None = None
    grammar_action: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.sequence_id, int) or self.sequence_id < 0:
            msg = f"sequence_id must be a non-negative integer, got {self.sequence_id!r}"
            raise BridgeError(msg)
        if not self.modality.strip():
            msg = "modality must not be empty"
            raise BridgeError(msg)
        if not self.intent.strip():
            msg = "intent must not be empty"
            raise BridgeError(msg)
        if not 0.0 <= self.confidence <= 1.0:
            msg = f"confidence must be within [0, 1], got {self.confidence}"
            raise BridgeError(msg)
        if not all(0.0 <= float(value) for value in self.probabilities.values()):
            msg = "probabilities must be non-negative"
            raise BridgeError(msg)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sequence_id": self.sequence_id,
            "timestamp": self.timestamp,
            "modality": self.modality,
            "intent": self.intent,
            "confidence": self.confidence,
            "probabilities": dict(self.probabilities),
            "artifact_gate": self.artifact_gate,
            "metadata": dict(self.metadata),
            **({"model_version": self.model_version} if self.model_version is not None else {}),
            **({"grammar_action": self.grammar_action} if self.grammar_action is not None else {}),
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, sort_keys=True)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> BridgePacket:
        if not isinstance(data, dict):
            msg = "bridge packet must be a JSON object"
            raise BridgeError(msg)
        missing = {"sequence_id", "timestamp", "modality", "intent", "confidence"} - set(data)
        if missing:
            msg = f"bridge packet is missing {sorted(missing)}"
            raise BridgeError(msg)
        probabilities = data.get("probabilities") or {}
        metadata = data.get("metadata") or {}
        if not isinstance(probabilities, dict) or not isinstance(metadata, dict):
            msg = "probabilities and metadata must be JSON objects"
            raise BridgeError(msg)
        return cls(
            sequence_id=int(data["sequence_id"]),
            timestamp=float(data["timestamp"]),
            modality=str(data["modality"]),
            intent=str(data["intent"]),
            confidence=float(data["confidence"]),
            probabilities={str(key): float(value) for key, value in probabilities.items()},
            artifact_gate=bool(data.get("artifact_gate", False)),
            metadata=dict(metadata),
            model_version=(
                str(data["model_version"]) if data.get("model_version") is not None else None
            ),
            grammar_action=(
                str(data["grammar_action"]) if data.get("grammar_action") is not None else None
            ),
        )


def synthetic_packets(
    count: int,
    *,
    modality: str | None = None,
    base_timestamp: float = SYNTHETIC_BASE_TIMESTAMP,
    interval: float = SYNTHETIC_INTERVAL,
) -> list[BridgePacket]:
    """Deterministic packets used by ``nios serve --frames`` and the lab."""
    if count < 0:
        msg = f"count must be >= 0, got {count}"
        raise BridgeError(msg)
    if interval < 0:
        msg = f"interval must be >= 0, got {interval}"
        raise BridgeError(msg)
    packets: list[BridgePacket] = []
    for index in range(count):
        intent = SYNTHETIC_INTENTS[index % len(SYNTHETIC_INTENTS)]
        probabilities = dict.fromkeys(SYNTHETIC_INTENTS, 0.05)
        probabilities[intent] = 0.85
        packets.append(
            BridgePacket(
                sequence_id=index,
                timestamp=base_timestamp + index * interval,
                modality=modality or SYNTHETIC_MODALITIES[index % len(SYNTHETIC_MODALITIES)],
                intent=intent,
                confidence=0.85,
                probabilities=probabilities,
                artifact_gate=index % 7 == 0,
                metadata={"synthetic": True, "frame": index},
            )
        )
    return packets


class _BridgeHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    bridge: NeuralBridgeServer


class _BridgeHandler(BaseHTTPRequestHandler):
    server_version = "NIOSBridge/1.0"

    @property
    def bridge(self) -> NeuralBridgeServer:
        return cast("_BridgeHTTPServer", self.server).bridge

    def log_message(self, format: str, *args: Any) -> None:
        """Silence per-request logging; the bridge is local and quiet."""

    # --- helpers --------------------------------------------------------

    def _send_json(self, status: int, payload: dict[str, Any]) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def _authorized(self) -> bool:
        token = self.bridge.token
        if token is None:
            return True
        candidates = [self.headers.get("X-NIOS-Token", "").strip()]
        authorization = self.headers.get("Authorization", "")
        if authorization.lower().startswith("bearer "):
            candidates.append(authorization[7:].strip())
        return any(
            candidate and hmac.compare_digest(candidate, token) for candidate in candidates
        )

    def _require_auth(self) -> bool:
        if self._authorized():
            return True
        self._send_json(401, {"error": "unauthorized"})
        return False

    # --- GET ------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: PLR0911 - one branch per route
        parsed = urlparse(self.path)
        if parsed.path == "/health":
            self._send_json(200, self.bridge.health())
            return
        if parsed.path == "/openapi.json":
            self._send_json(200, self.bridge.openapi())
            return
        if not self._require_auth():
            return
        if parsed.path == "/latest":
            packet = self.bridge.latest()
            if packet is None:
                self._send_json(404, {"error": "no packets published yet"})
            else:
                self._send_json(200, packet.to_dict())
            return
        if parsed.path == "/history":
            raw_limit = parse_qs(parsed.query).get("limit", [str(DEFAULT_HISTORY_LIMIT)])[0]
            try:
                limit = int(raw_limit)
            except ValueError:
                self._send_json(400, {"error": f"invalid limit {raw_limit!r}"})
                return
            if limit < 1:
                self._send_json(400, {"error": "limit must be >= 1"})
                return
            packets = self.bridge.history(limit)
            self._send_json(
                200,
                {"count": len(packets), "packets": [packet.to_dict() for packet in packets]},
            )
            return
        if parsed.path == "/stream":
            self._stream()
            return
        self._send_json(404, {"error": f"unknown route {parsed.path}"})

    def _stream(self) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "application/x-ndjson; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        listener = self.bridge._subscribe()
        self.bridge._active_streams += 1
        try:
            while not self.bridge._shutdown.is_set():
                try:
                    packet = listener.get(timeout=STREAM_POLL_SECONDS)
                except queue.Empty:
                    continue
                line = packet.to_json() + "\n"
                self.wfile.write(line.encode("utf-8"))
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass
        finally:
            self.bridge._active_streams -= 1
            self.bridge._unsubscribe(listener)

    # --- POST -----------------------------------------------------------

    def do_POST(self) -> None:
        parsed = urlparse(self.path)
        if not self._require_auth():
            return
        if parsed.path != "/publish":
            self._send_json(404, {"error": f"unknown route {parsed.path}"})
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length <= 0:
            self._send_json(400, {"error": "empty body"})
            return
        if length > MAX_BODY_BYTES:
            self._send_json(413, {"error": "payload too large"})
            return
        try:
            payload = json.loads(self.rfile.read(length).decode("utf-8"))
            packet = BridgePacket.from_dict(payload)
        except (
            UnicodeDecodeError,
            json.JSONDecodeError,
            BridgeError,
            TypeError,
            ValueError,
        ) as exc:
            self._send_json(400, {"error": f"invalid packet: {exc}"})
            return
        stored = self.bridge.publish(packet)
        self._send_json(201, {"packet": stored.to_dict()})


class NeuralBridgeServer:
    """Thread-safe local HTTP server for bridge packets."""

    def __init__(
        self,
        host: str = DEFAULT_HOST,
        port: int = 0,
        *,
        token: str | None = None,
        audit_log: TamperEvidentAuditLog | None = None,
        history_size: int = DEFAULT_HISTORY_SIZE,
    ) -> None:
        if not 0 <= port <= MAX_PORT:
            msg = f"port must be within [0, {MAX_PORT}], got {port}"
            raise BridgeError(msg)
        if history_size < 1:
            msg = f"history_size must be >= 1, got {history_size}"
            raise BridgeError(msg)
        if token is not None:
            token = token.strip()
            if not token:
                token = None
            elif len(token) < MIN_TOKEN_LENGTH:
                msg = f"token must have at least {MIN_TOKEN_LENGTH} characters"
                raise BridgeError(msg)

        self.host = host
        self._configured_port = port
        self.token = token
        self.audit_log = audit_log
        self.history_size = history_size
        self._lock = threading.Lock()
        self._history: deque[BridgePacket] = deque(maxlen=history_size)
        self._subscribers: set[queue.Queue[BridgePacket]] = set()
        self._shutdown = threading.Event()
        self._active_streams = 0
        self._published = 0
        self._started_at = 0.0
        self._server: _BridgeHTTPServer | None = None
        self._thread: threading.Thread | None = None

    # --- lifecycle ------------------------------------------------------

    def start(self) -> int:
        """Bind and serve in a daemon thread; return the effective port."""
        if self._server is not None:
            msg = "bridge server is already running"
            raise RuntimeError(msg)
        server = _BridgeHTTPServer((self.host, self._configured_port), _BridgeHandler)
        server.bridge = self
        self._server = server
        self._shutdown.clear()
        self._started_at = time.time()
        self._thread = threading.Thread(
            target=server.serve_forever,
            name="nios-bridge",
            daemon=True,
        )
        self._thread.start()
        return self.port

    def stop(self) -> None:
        """Stop serving; safe to call more than once."""
        self._shutdown.set()
        if self._server is None:
            return
        self._server.shutdown()
        self._server.server_close()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        self._server = None
        self._thread = None

    def __enter__(self) -> NeuralBridgeServer:
        self.start()
        return self

    def __exit__(self, *_exc: object) -> Literal[False]:
        self.stop()
        return False

    @property
    def running(self) -> bool:
        return self._server is not None

    @property
    def port(self) -> int:
        if self._server is not None:
            return int(self._server.server_address[1])
        return self._configured_port

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    # --- data -----------------------------------------------------------

    def publish(self, packet: BridgePacket) -> BridgePacket:
        """Append a packet and fan it out to every connected stream."""
        if not isinstance(packet, BridgePacket):
            msg = f"publish expects a BridgePacket, got {type(packet).__name__}"
            raise BridgeError(msg)
        with self._lock:
            self._history.append(packet)
            self._published += 1
            listeners = list(self._subscribers)
            if self.audit_log is not None:
                self.audit_log.record(
                    "bridge_packet",
                    {
                        "sequence_id": packet.sequence_id,
                        "modality": packet.modality,
                        "intent": packet.intent,
                        "confidence": packet.confidence,
                        "artifact_gate": packet.artifact_gate,
                    },
                    actor="bridge",
                )
        for listener in listeners:
            listener.put(packet)
        return packet

    def openapi(self) -> dict[str, Any]:
        """OpenAPI 3.1 contract served at ``GET /openapi.json``."""
        base_url = (
            self.url
            if self._server is not None
            else f"http://{DEFAULT_HOST}:{DEFAULT_PORT}"
        )
        return openapi_schema(base_url)

    def latest(self) -> BridgePacket | None:
        with self._lock:
            return self._history[-1] if self._history else None

    def history(self, limit: int | None = None) -> list[BridgePacket]:
        with self._lock:
            packets = list(self._history)
        if limit is None:
            return packets
        return packets[-limit:]

    def health(self) -> dict[str, Any]:
        from nios import __version__  # noqa: PLC0415 - avoids an import cycle

        with self._lock:
            latest = self._history[-1].to_dict() if self._history else None
            subscribers = len(self._subscribers)
            packets = self._published
        return {
            "status": "ok",
            "version": __version__,
            "host": self.host,
            "port": self.port,
            "running": self.running,
            "packets": packets,
            "subscribers": subscribers,
            "active_streams": self._active_streams,
            "authenticated": self.token is not None,
            "uptime_seconds": max(0.0, time.time() - self._started_at) if self.running else 0.0,
            "latest": latest,
        }

    # --- streaming ------------------------------------------------------

    def _subscribe(self) -> queue.Queue[BridgePacket]:
        listener: queue.Queue[BridgePacket] = queue.Queue()
        with self._lock:
            self._subscribers.add(listener)
        return listener

    def _unsubscribe(self, listener: queue.Queue[BridgePacket]) -> None:
        with self._lock:
            self._subscribers.discard(listener)


class NeuralBridgeClient:
    """Small urllib client for a local bridge server."""

    def __init__(
        self,
        base_url: str = f"http://{DEFAULT_HOST}:{DEFAULT_PORT}",
        *,
        token: str | None = None,
        timeout: float = 5.0,
    ) -> None:
        if timeout <= 0:
            msg = f"timeout must be positive, got {timeout}"
            raise BridgeError(msg)
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if self.token:
            headers["X-NIOS-Token"] = self.token
        return headers

    def _request(self, method: str, path: str, payload: dict[str, Any] | None = None) -> Any:
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        request = Request(  # noqa: S310 - loopback base_url only
            f"{self.base_url}{path}",
            data=data,
            method=method,
            headers=self._headers(),
        )
        try:
            with urlopen(request, timeout=self.timeout) as response:  # noqa: S310
                return json.loads(response.read().decode("utf-8"))
        except HTTPError as exc:
            message = exc.read().decode("utf-8", errors="replace")
            error = f"HTTP {exc.code}: {message}"
            raise BridgeClientError(error) from exc
        except (URLError, TimeoutError) as exc:
            error = f"bridge unreachable at {self.base_url}: {exc}"
            raise BridgeClientError(error) from exc

    def health(self) -> dict[str, Any]:
        result: dict[str, Any] = self._request("GET", "/health")
        return result

    def openapi(self) -> dict[str, Any]:
        """Fetch the bridge OpenAPI 3.1 contract."""
        result: dict[str, Any] = self._request("GET", "/openapi.json")
        return result

    def latest(self) -> BridgePacket | None:
        try:
            payload = self._request("GET", "/latest")
        except BridgeClientError as exc:
            if "HTTP 404" in str(exc):
                return None
            raise
        return BridgePacket.from_dict(payload)

    def history(self, limit: int = DEFAULT_HISTORY_LIMIT) -> list[BridgePacket]:
        if limit < 1:
            msg = f"limit must be >= 1, got {limit}"
            raise BridgeError(msg)
        payload = self._request("GET", f"/history?limit={limit}")
        return [BridgePacket.from_dict(packet) for packet in payload["packets"]]

    def publish(self, packet: BridgePacket) -> BridgePacket:
        payload = self._request("POST", "/publish", packet.to_dict())
        return BridgePacket.from_dict(payload["packet"])

    def stream(self, limit: int | None = None) -> Iterator[BridgePacket]:
        """Iterate new packets as NDJSON until ``limit`` or disconnection."""
        request = Request(  # noqa: S310 - loopback base_url only
            f"{self.base_url}/stream",
            headers={**self._headers(), "Accept": "application/x-ndjson"},
        )
        try:
            response = urlopen(request, timeout=self.timeout)  # noqa: S310
        except (HTTPError, URLError) as exc:
            error = f"stream failed: {exc}"
            raise BridgeClientError(error) from exc
        received = 0
        try:
            for line in response:
                stripped = line.strip()
                if not stripped:
                    continue
                yield BridgePacket.from_dict(json.loads(stripped.decode("utf-8")))
                received += 1
                if limit is not None and received >= limit:
                    break
        except (TimeoutError, OSError) as exc:
            error = f"stream timed out or disconnected: {exc}"
            raise BridgeClientError(error) from exc
        finally:
            response.close()


def openapi_schema(base_url: str | None = None) -> dict[str, Any]:
    """Return the OpenAPI 3.1 contract for the bridge routes."""
    from nios import __version__  # noqa: PLC0415 - avoids an import cycle

    url = (base_url or f"http://{DEFAULT_HOST}:{DEFAULT_PORT}").rstrip("/")
    packet_ref = {"$ref": "#/components/schemas/BridgePacket"}
    error_ref = {"$ref": "#/components/schemas/Error"}
    return {
        "openapi": OPENAPI_VERSION,
        "info": {
            "title": "NIOS External Neural Bridge",
            "version": __version__,
            "description": "Decoding packets over loopback HTTP for Unity, web, robotics and IoT.",
            "license": {"name": "MIT"},
        },
        "servers": [{"url": url}],
        "paths": {
            "/health": {
                "get": {
                    "operationId": "getHealth",
                    "summary": "Liveness and counters (public)",
                    "responses": {
                        "200": {
                            "description": "Bridge health",
                            "content": {
                                "application/json": {
                                    "schema": {"$ref": "#/components/schemas/Health"}
                                }
                            },
                        }
                    },
                }
            },
            "/latest": {
                "get": {
                    "operationId": "getLatest",
                    "summary": "Most recent packet",
                    "security": [{"bearerAuth": []}, {"tokenAuth": []}],
                    "responses": {
                        "200": {
                            "description": "Latest packet",
                            "content": {"application/json": {"schema": packet_ref}},
                        },
                        "401": {"description": "Unauthorized", "content": {
                            "application/json": {"schema": error_ref}
                        }},
                        "404": {"description": "No packet yet", "content": {
                            "application/json": {"schema": error_ref}
                        }},
                    },
                }
            },
            "/history": {
                "get": {
                    "operationId": "getHistory",
                    "summary": "Chronological backlog",
                    "security": [{"bearerAuth": []}, {"tokenAuth": []}],
                    "parameters": [
                        {
                            "name": "limit",
                            "in": "query",
                            "required": False,
                            "schema": {
                                "type": "integer",
                                "minimum": 1,
                                "default": DEFAULT_HISTORY_LIMIT,
                            },
                        }
                    ],
                    "responses": {
                        "200": {
                            "description": "History page",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "$ref": "#/components/schemas/HistoryResponse"
                                    }
                                }
                            },
                        },
                        "400": {"description": "Invalid limit", "content": {
                            "application/json": {"schema": error_ref}
                        }},
                        "401": {"description": "Unauthorized", "content": {
                            "application/json": {"schema": error_ref}
                        }},
                    },
                }
            },
            "/stream": {
                "get": {
                    "operationId": "streamPackets",
                    "summary": "Newline-delimited JSON stream of new packets",
                    "security": [{"bearerAuth": []}, {"tokenAuth": []}],
                    "responses": {
                        "200": {
                            "description": "NDJSON stream",
                            "content": {
                                "application/x-ndjson": {
                                    "schema": {"type": "string"}
                                }
                            },
                        },
                        "401": {"description": "Unauthorized", "content": {
                            "application/json": {"schema": error_ref}
                        }},
                    },
                }
            },
            "/openapi.json": {
                "get": {
                    "operationId": "getOpenApi",
                    "summary": "This contract (public)",
                    "responses": {"200": {"description": "OpenAPI document"}},
                }
            },
            "/publish": {
                "post": {
                    "operationId": "publishPacket",
                    "summary": "Publish a packet from an external engine",
                    "security": [{"bearerAuth": []}, {"tokenAuth": []}],
                    "requestBody": {
                        "required": True,
                        "content": {"application/json": {"schema": packet_ref}},
                    },
                    "responses": {
                        "201": {
                            "description": "Packet stored",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "object",
                                        "properties": {"packet": packet_ref},
                                        "required": ["packet"],
                                    }
                                }
                            },
                        },
                        "400": {"description": "Invalid packet", "content": {
                            "application/json": {"schema": error_ref}
                        }},
                        "401": {"description": "Unauthorized", "content": {
                            "application/json": {"schema": error_ref}
                        }},
                    },
                }
            },
        },
        "components": {
            "securitySchemes": {
                "bearerAuth": {"type": "http", "scheme": "bearer"},
                "tokenAuth": {"type": "apiKey", "in": "header", "name": "X-NIOS-Token"},
            },
            "schemas": {
                "BridgePacket": {
                    "type": "object",
                    "required": [
                        "sequence_id",
                        "timestamp",
                        "modality",
                        "intent",
                        "confidence",
                    ],
                    "properties": {
                        "sequence_id": {"type": "integer", "minimum": 0},
                        "timestamp": {"type": "number"},
                        "modality": {"type": "string"},
                        "intent": {"type": "string"},
                        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                        "probabilities": {
                            "type": "object",
                            "additionalProperties": {"type": "number", "minimum": 0},
                        },
                        "artifact_gate": {"type": "boolean"},
                        "metadata": {"type": "object", "additionalProperties": True},
                    },
                },
                "Error": {
                    "type": "object",
                    "required": ["error"],
                    "properties": {"error": {"type": "string"}},
                },
                "Health": {
                    "type": "object",
                    "required": ["status", "version", "running", "packets"],
                    "properties": {
                        "status": {"type": "string"},
                        "version": {"type": "string"},
                        "host": {"type": "string"},
                        "port": {"type": "integer"},
                        "running": {"type": "boolean"},
                        "packets": {"type": "integer"},
                        "subscribers": {"type": "integer"},
                        "active_streams": {"type": "integer"},
                        "authenticated": {"type": "boolean"},
                        "uptime_seconds": {"type": "number"},
                        "latest": {"oneOf": [packet_ref, {"type": "null"}]},
                    },
                },
                "HistoryResponse": {
                    "type": "object",
                    "required": ["count", "packets"],
                    "properties": {
                        "count": {"type": "integer"},
                        "packets": {"type": "array", "items": packet_ref},
                    },
                },
            },
        },
    }


@dataclass(frozen=True)
class SdkBundle:
    """Generated client source files for one target language."""

    target: str
    base_url: str
    files: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "base_url": self.base_url,
            "files": dict(self.files),
        }

    def write(self, directory: str | Path) -> Path:
        """Write every generated file under ``directory`` and return it."""
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        for name, content in self.files.items():
            (root / name).write_text(content, encoding="utf-8")
        return root


_TYPESCRIPT_TEMPLATE = '''/**
 * NIOS External Neural Bridge client (OpenAPI 3.1, generated by NIOS).
 * Base URL: __BASE_URL__
 */

export interface BridgePacket {
  sequence_id: number;
  timestamp: number;
  modality: string;
  intent: string;
  confidence: number;
  probabilities?: Record<string, number>;
  artifact_gate?: boolean;
  metadata?: Record<string, unknown>;
}

export class NiosBridgeClient {
  constructor(private readonly baseUrl = "__BASE_URL__", private readonly token?: string) {}

  private headers(): Record<string, string> {
    const headers: Record<string, string> = { Accept: "application/json" };
    if (this.token) headers["X-NIOS-Token"] = this.token;
    return headers;
  }

  async health(): Promise<Record<string, unknown>> {
    return this.get("/health");
  }

  async latest(): Promise<BridgePacket | null> {
    const response = await fetch(`${this.baseUrl}/latest`, { headers: this.headers() });
    if (response.status === 404) return null;
    if (!response.ok) throw new Error(`NIOS bridge ${response.status}`);
    return response.json() as Promise<BridgePacket>;
  }

  async history(limit = 20): Promise<BridgePacket[]> {
    const page = await this.get(`/history?limit=${limit}`);
    return page.packets as BridgePacket[];
  }

  async publish(packet: BridgePacket): Promise<BridgePacket> {
    const response = await fetch(`${this.baseUrl}/publish`, {
      method: "POST",
      headers: { ...this.headers(), "Content-Type": "application/json" },
      body: JSON.stringify(packet),
    });
    if (!response.ok) throw new Error(`NIOS bridge ${response.status}`);
    return (await response.json()).packet as BridgePacket;
  }

  async *stream(): AsyncGenerator<BridgePacket> {
    const response = await fetch(`${this.baseUrl}/stream`, { headers: this.headers() });
    if (!response.ok) throw new Error(`NIOS bridge ${response.status}`);
    const reader = response.body?.getReader();
    if (!reader) return;
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const lines = buffer.split("\\n");
      buffer = lines.pop() ?? "";
      for (const line of lines) if (line.trim()) yield JSON.parse(line) as BridgePacket;
    }
  }

  private async get(path: string): Promise<any> {
    const response = await fetch(`${this.baseUrl}${path}`, { headers: this.headers() });
    if (!response.ok) throw new Error(`NIOS bridge ${response.status}`);
    return response.json();
  }
}
'''

_CSHARP_TEMPLATE = '''// NIOS External Neural Bridge client (OpenAPI 3.1, generated by NIOS).
// Base URL: __BASE_URL__
using System;
using System.Collections.Generic;
using System.Net.Http;
using System.Net.Http.Json;
using System.Text.Json;
using System.Text.Json.Serialization;
using System.Threading.Tasks;

namespace Nios.Bridge;

public sealed record BridgePacket(
    [property: JsonPropertyName("sequence_id")] long SequenceId,
    [property: JsonPropertyName("timestamp")] double Timestamp,
    [property: JsonPropertyName("modality")] string Modality,
    [property: JsonPropertyName("intent")] string Intent,
    [property: JsonPropertyName("confidence")] double Confidence,
    [property: JsonPropertyName("probabilities")] Dictionary<string, double>? Probabilities = null,
    [property: JsonPropertyName("artifact_gate")] bool ArtifactGate = false,
    [property: JsonPropertyName("metadata")] Dictionary<string, object>? Metadata = null);

public sealed class NiosBridgeClient
{
    private readonly HttpClient _http;

    public NiosBridgeClient(string baseUrl = "__BASE_URL__", string? token = null)
    {
        _http = new HttpClient { BaseAddress = new Uri(baseUrl.TrimEnd('/') + "/") };
        if (!string.IsNullOrEmpty(token)) _http.DefaultRequestHeaders.Add("X-NIOS-Token", token);
    }

    public Task<JsonElement> HealthAsync() => GetAsync("health");
    public Task<BridgePacket?> LatestAsync() => GetAsync<BridgePacket>("latest");

    public async Task<List<BridgePacket>> HistoryAsync(int limit = 20)
    {
        var page = await GetAsync("history?limit=" + limit);
        return page.GetProperty("packets").Deserialize<List<BridgePacket>>() ?? new();
    }

    public async Task<BridgePacket?> PublishAsync(BridgePacket packet)
    {
        var response = await _http.PostAsJsonAsync("publish", packet);
        response.EnsureSuccessStatusCode();
        var document = await response.Content.ReadFromJsonAsync<JsonElement>();
        return document.GetProperty("packet").Deserialize<BridgePacket>();
    }

    private async Task<JsonElement> GetAsync(string path)
    {
        var response = await _http.GetAsync(path);
        response.EnsureSuccessStatusCode();
        return await response.Content.ReadFromJsonAsync<JsonElement>();
    }

    private async Task<T?> GetAsync<T>(string path) where T : class
    {
        var response = await _http.GetAsync(path);
        if (response.StatusCode == System.Net.HttpStatusCode.NotFound) return null;
        response.EnsureSuccessStatusCode();
        return await response.Content.ReadFromJsonAsync<T>();
    }
}
'''

_PYTHON_TEMPLATE = '''"""NIOS External Neural Bridge client (OpenAPI 3.1, generated by NIOS).

Base URL: __BASE_URL__

Usage::

    client = NiosBridgeClient(token="...")
    print(client.health())
    for packet in client.stream(limit=3):
        print(packet["intent"])
"""

from __future__ import annotations

import json
from typing import Any, Iterator
from urllib.request import Request, urlopen


class NiosBridgeClient:
    def __init__(
        self,
        base_url: str = "__BASE_URL__",
        token: str | None = None,
        timeout: float = 5.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.token = token
        self.timeout = timeout

    def _headers(self) -> dict[str, str]:
        headers = {"Accept": "application/json"}
        if self.token:
            headers["X-NIOS-Token"] = self.token
        return headers

    def _get(self, path: str) -> Any:
        request = Request(self.base_url + path, headers=self._headers())
        with urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))

    def health(self) -> dict[str, Any]:
        return self._get("/health")

    def latest(self) -> dict[str, Any] | None:
        try:
            return self._get("/latest")
        except Exception as exc:
            if "404" in str(exc):
                return None
            raise

    def history(self, limit: int = 20) -> list[dict[str, Any]]:
        return self._get(f"/history?limit={limit}")["packets"]

    def publish(self, packet: dict[str, Any]) -> dict[str, Any]:
        body = json.dumps(packet).encode("utf-8")
        request = Request(
            self.base_url + "/publish",
            data=body,
            method="POST",
            headers={**self._headers(), "Content-Type": "application/json"},
        )
        with urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read().decode("utf-8"))["packet"]

    def stream(self, limit: int | None = None) -> Iterator[dict[str, Any]]:
        request = Request(self.base_url + "/stream", headers=self._headers())
        response = urlopen(request, timeout=self.timeout)
        received = 0
        try:
            for line in response:
                if line.strip():
                    yield json.loads(line.decode("utf-8"))
                    received += 1
                    if limit is not None and received >= limit:
                        break
        except (TimeoutError, OSError) as exc:
            raise RuntimeError(f"stream timed out or disconnected: {exc}") from exc
        finally:
            response.close()
'''

_SDK_TEMPLATES = {
    "typescript": ("NiosBridgeClient.ts", _TYPESCRIPT_TEMPLATE),
    "csharp": ("NiosBridgeClient.cs", _CSHARP_TEMPLATE),
    "python": ("nios_bridge_client.py", _PYTHON_TEMPLATE),
}


def generate_client_sdk(
    target: str = "typescript", *, base_url: str = f"http://{DEFAULT_HOST}:{DEFAULT_PORT}"
) -> SdkBundle:
    """Render a typed client SDK for ``typescript``, ``csharp`` or ``python``."""
    if target not in SDK_TARGETS:
        msg = f"target must be one of {list(SDK_TARGETS)}, got {target!r}"
        raise BridgeError(msg)
    if not base_url.strip():
        msg = "base_url must not be empty"
        raise BridgeError(msg)
    filename, template = _SDK_TEMPLATES[target]
    content = template.replace("__BASE_URL__", base_url.rstrip("/"))
    return SdkBundle(target=target, base_url=base_url.rstrip("/"), files={filename: content})
