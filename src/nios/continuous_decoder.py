"""Continuous real-time decoder (NIOS v2.2).

Wraps a ``NeuralAPI`` with a thread-safe circular buffer, sliding windows,
temporal smoothing (moving average of probabilities) and a refractory
(debounce) period to avoid jitter on the 4-class output.
"""

from __future__ import annotations

import threading
import time
from collections import Counter, deque
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from nios.neural_api import NeuralAPI
from nios.types import ConsentLevel, NeuralSignal

FloatList = list[float]


@dataclass
class ContinuousPrediction:
    """Result of one continuous-decoding step."""

    __hash__ = object.__hash__

    intent: str = "idle_observe"
    confidence: float = 0.0
    probabilities: dict[str, float] = field(default_factory=dict)
    raw_intent: str = "idle_observe"
    accepted: bool = True
    artifact: bool = False
    abstained: bool = False
    dropped_deadline: bool = False
    deadline_miss: bool = False
    processing_ms: float | None = None
    timestamp: float = field(default_factory=time.time)
    metadata: dict[str, Any] = field(default_factory=dict)

    def __getitem__(self, key: str) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        return self.metadata.get(key)

    def get(self, key: str, default: Any = None) -> Any:
        if hasattr(self, key):
            return getattr(self, key)
        return self.metadata.get(key, default)

    def __eq__(self, other: Any) -> bool:
        if isinstance(other, str):
            return self.intent == other
        return super().__eq__(other)

    def __str__(self) -> str:
        return self.intent


class ContinuousDecoder:
    """Sliding-window, smoothed, debounced real-time decoder."""

    def __init__(  # noqa: PLR0913, PLR0912, PLR0915
        self,
        api: Any = None,
        neural_api: Any = None,
        model: Any = None,
        window_size: int | None = None,
        window_samples: int | None = None,
        window_length: int | None = None,
        update_interval: float = 0.1,
        update_interval_ms: float | None = None,
        step_size: int | None = None,
        stride: int | None = None,
        sample_rate: int = 250,
        sampling_rate: int | None = None,
        smoothing_window: int = 5,
        smoothing: int | None = None,
        average_window: int | None = None,
        refractory_period: float = 0.2,
        refractory: float | None = None,
        refractory_ms: float | None = None,
        n_classes: int = 4,
        consent: ConsentLevel = ConsentLevel.READ_ONLY,
        source: Any = None,
        callback: Callable[[ContinuousPrediction], None] | None = None,
        latency_budget_ms: float | None = None,
        enforce_latency_budget: bool | None = None,
        clock: Callable[[], float] | None = None,
        **kwargs: Any,
    ) -> None:
        if sampling_rate is not None:
            sample_rate = int(sampling_rate)
        self.sample_rate = int(sample_rate)
        self.api = api if api is not None else (neural_api if neural_api is not None else model)
        if self.api is None:
            self.api = NeuralAPI()
        # window size
        ws = window_size if window_size is not None else window_samples
        if ws is None:
            ws = window_length
        if ws is None:
            ws = kwargs.get("buffer_size", kwargs.get("buffer", 256))
        self.window_size = int(ws if ws is not None else 256)
        # update interval
        if update_interval_ms is not None:
            update_interval = float(update_interval_ms) / 1000.0
        if isinstance(update_interval, (int, float)) and update_interval > 1.0:
            # treat large values as milliseconds
            update_interval = float(update_interval) / 1000.0
        if step_size is not None:
            if step_size > 1:
                self._update_every = int(step_size)
            else:
                self._update_every = max(1, round(self.sample_rate * update_interval))
        elif stride is not None:
            self._update_every = max(1, stride)
        else:
            self._update_every = max(1, round(self.sample_rate * float(update_interval)))
        # smoothing
        sw = smoothing if smoothing is not None else average_window
        if sw is None:
            sw = smoothing_window
        self.smoothing_window = max(1, int(sw))
        # refractory
        rp = refractory if refractory is not None else refractory_period
        if refractory_ms is not None:
            rp = float(refractory_ms) / 1000.0
        if isinstance(rp, (int, float)) and rp > 1.0:
            rp = float(rp) / 1000.0
        self.refractory_period = float(rp)
        self._refractory_samples = max(1, round(self.sample_rate * self.refractory_period))
        self.n_classes = int(n_classes)
        self.consent = consent

        self._buffer: deque[FloatList] = deque(maxlen=self.window_size)
        self._lock = threading.RLock()
        self._prob_history: deque[dict[str, float]] = deque(maxlen=self.smoothing_window)
        self._intent_history: deque[str] = deque(maxlen=self.smoothing_window)
        self._confidence_history: deque[float] = deque(maxlen=self.smoothing_window)
        self._last_prediction: ContinuousPrediction | None = None
        self._accepted_intent: str | None = None
        self._accepted_samples: int = 0
        self._samples_seen: int = 0
        self._samples_since_update: int = 0
        self._last_artifact: bool = False
        self._last_abstained: bool = False
        self._artifact_count: int = 0
        self._running: bool = False
        self._thread: threading.Thread | None = None
        self._source = source
        self._callback = callback
        api_config = getattr(self.api, "config", None)
        if latency_budget_ms is None:
            latency_budget_ms = float(getattr(api_config, "latency_budget_ms", 100.0))
        self.latency_budget_ms = float(latency_budget_ms)
        if enforce_latency_budget is None:
            enforce_latency_budget = bool(
                getattr(api_config, "enforce_latency_budget", True)
            )
        self.enforce_latency_budget = bool(enforce_latency_budget)
        self._processing_history: deque[float] = deque(maxlen=1000)
        self._deadline_miss_count: int = 0
        self._decision_count: int = 0
        self._consecutive_deadline_misses: int = 0
        self._clock: Callable[[], float] = clock or time.perf_counter

    # ------------------------------------------------------------------ #
    # Properties
    # ------------------------------------------------------------------ #
    @property
    def latest(self) -> ContinuousPrediction | None:
        return self._last_prediction

    @property
    def latest_prediction(self) -> ContinuousPrediction | None:
        return self._last_prediction

    @property
    def prediction(self) -> ContinuousPrediction | None:
        return self._last_prediction

    @property
    def last_prediction(self) -> ContinuousPrediction | None:
        return self._last_prediction

    @property
    def last_intent(self) -> str | None:
        return self._last_prediction.intent if self._last_prediction else None

    @property
    def current_intent(self) -> str | None:
        return self.last_intent

    @property
    def current_prediction(self) -> ContinuousPrediction | None:
        return self._last_prediction

    @property
    def artifact_detected(self) -> bool:
        return self._last_artifact

    @property
    def last_artifact(self) -> bool:
        return self._last_artifact

    @property
    def artifact_count(self) -> int:
        return self._artifact_count

    @property
    def is_running(self) -> bool:
        return self._running

    @property
    def running(self) -> bool:
        return self._running

    @property
    def buffer_size(self) -> int:
        with self._lock:
            return len(self._buffer)

    @property
    def deadline_misses(self) -> int:
        return int(self._deadline_miss_count)

    @property
    def deadline_miss_rate(self) -> float:
        if self._decision_count <= 0:
            return 0.0
        return float(self._deadline_miss_count / self._decision_count)

    @property
    def jitter_ms(self) -> float:
        if not self._processing_history:
            return 0.0
        values = np.asarray(list(self._processing_history), dtype=float)
        return float(np.std(values))

    @property
    def consecutive_deadline_misses(self) -> int:
        return int(self._consecutive_deadline_misses)

    def _apply_deadline(
        self, pred: ContinuousPrediction, started: float
    ) -> ContinuousPrediction:
        processing_ms = (self._clock() - started) * 1000.0
        pred.processing_ms = processing_ms
        pred.metadata["processing_ms"] = round(processing_ms, 3)
        self._processing_history.append(processing_ms)
        self._decision_count += 1
        budget = float(self.latency_budget_ms)
        miss = bool(
            self.enforce_latency_budget and budget > 0.0 and processing_ms > budget
        )
        if miss:
            self._deadline_miss_count += 1
            self._consecutive_deadline_misses += 1
            original_intent = pred.intent
            pred.raw_intent = original_intent
            pred.deadline_miss = True
            pred.dropped_deadline = True
            pred.metadata["dropped_deadline"] = True
            pred.metadata["deadline_miss"] = True
            pred.metadata["original_intent"] = original_intent
            pred.metadata["deadline_budget_ms"] = budget
            pred.metadata["consecutive_deadline_misses"] = (
                self._consecutive_deadline_misses
            )
            pred.intent = "idle_observe"
            pred.confidence = 0.0
            pred.accepted = False
        else:
            self._consecutive_deadline_misses = 0
        return pred

    @property
    def smoothed_probabilities(self) -> dict[str, float]:
        if not self._prob_history:
            return {}
        keys: set[str] = set()
        for p in self._prob_history:
            keys.update(p.keys())
        out: dict[str, float] = {}
        for key in keys:
            vals = [p.get(key, 0.0) for p in self._prob_history]
            out[key] = float(np.mean(vals)) if vals else 0.0
        return out

    # ------------------------------------------------------------------ #
    # Normalisation
    # ------------------------------------------------------------------ #
    def _normalize(self, sample: Any) -> tuple[FloatList, NeuralSignal]:
        if isinstance(sample, NeuralSignal):
            signal = sample
            channels = [float(x) for x in sample.channels]
            return channels, signal
        if isinstance(sample, dict):
            channels_raw = sample.get("channels", sample.get("data", []))
            channels = [float(x) for x in (channels_raw or [])]
            signal = NeuralSignal(
                channels=channels,
                sample_rate=int(sample.get("sample_rate", self.sample_rate)),
                source=str(sample.get("source", "continuous")),
            )
            return channels, signal
        arr = np.asarray(sample, dtype=float)
        if arr.ndim == 2:  # noqa: PLR2004
            # treat as a single multi-channel sample by flattening last row
            arr = arr.reshape(-1)
        channels = [float(x) for x in arr.ravel().tolist()]
        signal = NeuralSignal(channels=channels, sample_rate=self.sample_rate, source="continuous")
        return channels, signal

    # ------------------------------------------------------------------ #
    # Core
    # ------------------------------------------------------------------ #
    def push(self, sample: Any) -> ContinuousPrediction:  # noqa: PLR0915
        channels, signal = self._normalize(sample)
        with self._lock:
            started = self._clock()
            self._samples_seen += 1
            artifact = False
            try:
                artifact = bool(self.api.signal_has_artifact(signal))
            except Exception:
                artifact = False
            self._last_artifact = artifact
            if artifact:
                self._artifact_count += 1

            self._buffer.append(channels)
            self._samples_since_update += 1

            # Always feed the underlying API so its internal window advances.
            packet = None
            if not artifact:
                try:
                    packet = self.api.decode(signal, self.consent)
                except Exception:
                    packet = None

            # Decide whether to emit a smoothed prediction this step.
            emit = (not artifact) and (
                self._samples_since_update >= self._update_every
                and len(self._buffer) >= min(self.window_size, self._update_every)
            )

            if artifact:
                pred = ContinuousPrediction(
                    intent="idle_observe",
                    confidence=0.0,
                    raw_intent="artifact_rejected",
                    accepted=False,
                    artifact=True,
                    timestamp=time.time(),
                    metadata={"backend": "artifact_gate", "artifact_rejected": True},
                )
                self._last_prediction = pred
                self._samples_since_update = 0
                self._invoke_callback(pred)
                return pred

            if packet is not None:
                raw_intent = str(getattr(packet, "intent", "idle_observe"))
                confidence = float(getattr(packet, "confidence", 0.0))
                probs: dict[str, float] = {}
                meta = getattr(packet, "metadata", {}) or {}
                if isinstance(meta, dict):
                    probs = meta.get("probabilities") or meta.get("class_probabilities") or {}
                    self._last_abstained = bool(meta.get("abstained"))
                if not isinstance(probs, dict) or not probs:
                    probs = {raw_intent: confidence}
                self._prob_history.append({str(k): float(v) for k, v in probs.items()})
                self._intent_history.append(raw_intent)
                self._confidence_history.append(confidence)

            if emit:
                pred = self._smooth_and_debounce()
                pred = self._apply_deadline(pred, started)
                self._last_prediction = pred
                self._samples_since_update = 0
                self._invoke_callback(pred)
                return pred

            # No new smoothed output this step: return last or a raw one.
            if self._last_prediction is not None:
                return self._last_prediction
            raw_intent = "idle_observe"
            if packet is not None:
                raw_intent = str(getattr(packet, "intent", "idle_observe"))
            pred = ContinuousPrediction(
                intent=raw_intent,
                confidence=float(getattr(packet, "confidence", 0.0)) if packet is not None else 0.0,
                raw_intent=raw_intent,
                accepted=True,
                artifact=False,
                abstained=self._last_abstained,
                timestamp=time.time(),
            )
            self._last_prediction = pred
            return pred

    def push_sample(self, sample: Any) -> ContinuousPrediction:
        return self.push(sample)

    def add_sample(self, sample: Any) -> ContinuousPrediction:
        return self.push(sample)

    def feed(self, sample: Any) -> ContinuousPrediction:
        return self.push(sample)

    def update(self, sample: Any) -> ContinuousPrediction:
        return self.push(sample)

    def ingest(self, sample: Any) -> ContinuousPrediction:
        return self.push(sample)

    def push_chunk(self, samples: Any) -> list[ContinuousPrediction]:
        results: list[ContinuousPrediction] = []
        for sample in samples:
            results.append(self.push(sample))
        return results

    def feed_chunk(self, samples: Any) -> list[ContinuousPrediction]:
        return self.push_chunk(samples)

    def extend(self, samples: Any) -> list[ContinuousPrediction]:
        return self.push_chunk(samples)

    def _smooth_and_debounce(self) -> ContinuousPrediction:
        probs = self.smoothed_probabilities
        if probs:
            raw_intent = max(probs.items(), key=lambda kv: kv[1])[0]
            confidence = float(probs[raw_intent])
        else:
            if self._intent_history:
                raw_intent = Counter(self._intent_history).most_common(1)[0][0]
            else:
                raw_intent = "idle_observe"
            confidence = (
                float(np.mean(self._confidence_history)) if self._confidence_history else 0.0
            )
        if not probs:
            probs = {raw_intent: confidence}

        # majority fallback for intent if probabilities degenerate
        if raw_intent not in probs:
            probs[raw_intent] = confidence

        # Debounce / refractory
        now_samples = self._samples_seen
        accepted = True
        if self._accepted_intent is None:
            self._accepted_intent = raw_intent
            self._accepted_samples = now_samples
        elif raw_intent != self._accepted_intent:
            elapsed_samples = now_samples - self._accepted_samples
    
            # time-based: allow switch if refractory_period elapsed since last accept
            # We track acceptance time in samples; convert.
            if elapsed_samples >= self._refractory_samples:
                self._accepted_intent = raw_intent
                self._accepted_samples = now_samples
                accepted = True
            else:
                raw_intent = self._accepted_intent
                accepted = False
        else:
            self._accepted_samples = now_samples
            accepted = True

        smoothed_probs = dict(probs)
        if raw_intent != max(smoothed_probs, key=lambda k: smoothed_probs[k]):
            # keep consistency
            smoothed_probs[raw_intent] = max(smoothed_probs.get(raw_intent, 0.0), confidence)

        pred = ContinuousPrediction(
            intent=raw_intent,
            confidence=float(confidence),
            probabilities=smoothed_probs,
            raw_intent=raw_intent,
            accepted=accepted,
            artifact=False,
            abstained=self._last_abstained,
            timestamp=time.time(),
            metadata={
                "smoothed": True,
                "refractory_samples": self._refractory_samples,
                "abstained": self._last_abstained,
            },
        )
        return pred

    def _invoke_callback(self, pred: ContinuousPrediction) -> None:
        cb = self._callback
        if cb is not None:
            try:
                cb(pred)
            except Exception:  # noqa: S110
                pass

    # ------------------------------------------------------------------ #
    # Decode / predict entry points
    # ------------------------------------------------------------------ #
    def decode(self) -> ContinuousPrediction | None:
        return self._last_prediction

    def predict(self) -> ContinuousPrediction | None:
        return self._last_prediction

    def process(self) -> ContinuousPrediction | None:
        return self._last_prediction

    def run_once(self) -> ContinuousPrediction | None:
        return self._last_prediction

    # ------------------------------------------------------------------ #
    # Threading
    # ------------------------------------------------------------------ #
    def start(
        self,
        source: Any = None,
        callback: Callable[[ContinuousPrediction], None] | None = None,
    ) -> bool:
        if source is not None:
            self._source = source
        if callback is not None:
            self._callback = callback
        if self._running:
            return False
        self._running = True
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        return True

    def _run_loop(self) -> None:
        while self._running:
            src = self._source
            if src is None:
                time.sleep(0.05)
                continue
            try:
                if hasattr(src, "read_signal"):
                    sig = src.read_signal()
                elif hasattr(src, "pull_sample"):
                    channels, _ts = src.pull_sample()
                    sig = NeuralSignal(
                        channels=list(channels),
                        sample_rate=self.sample_rate,
                        source="lsl",
                    )
                else:
                    time.sleep(0.05)
                    continue
            except Exception:
                time.sleep(0.01)
                continue
            try:
                self.push(sig)
            except Exception:  # noqa: S110
                pass
            time.sleep(1.0 / max(1, self.sample_rate))

    def stop(self) -> bool:
        self._running = False
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)
        self._thread = None
        return True

    def reset(self) -> None:
        with self._lock:
            self._buffer.clear()
            self._prob_history.clear()
            self._intent_history.clear()
            self._confidence_history.clear()
            self._last_prediction = None
            self._accepted_intent = None
            self._accepted_samples = 0
            self._samples_seen = 0
            self._samples_since_update = 0
            self._last_artifact = False
            self._artifact_count = 0
            self._processing_history.clear()
            self._deadline_miss_count = 0
            self._decision_count = 0
            self._consecutive_deadline_misses = 0

    def clear(self) -> None:
        self.reset()


# Aliases
ContinuousStreamDecoder = ContinuousDecoder
StreamingDecoder = ContinuousDecoder
RealtimeDecoder = ContinuousDecoder
ContinuousDecoderEngine = ContinuousDecoder