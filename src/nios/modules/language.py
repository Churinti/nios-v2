"""Language module v2.0 - Local SLM with ONNX Runtime and rule-based fallback."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import unicodedata
from pathlib import Path
from typing import Any, ClassVar

from nios.types import (
    CognitiveDomain,
    CognitivePacket,
    CognitiveResponse,
)

try:
    import numpy as np
    import onnxruntime as ort
    _ONNX_AVAILABLE = True
except ImportError:
    _ONNX_AVAILABLE = False

logger = logging.getLogger(__name__)

# Dimensão da representação usada pelo SLM. O script de treino e a inferência
# precisam usar o mesmo valor.
FEATURE_DIM = 24

# Confiança mínima do ONNX. Abaixo deste valor, as regras respondem.
ONNX_CONFIDENCE_THRESHOLD = 0.5

# Intenções do SLM v2 (dataset curado).
INTENT_LABELS_V2 = (
    "move_left",
    "move_right",
    "move_up",
    "move_down",
    "select",
    "cancel",
    "enter_rest_state",
    "abort",
    "resume",
    "maintain_state",
    "query_knowledge",
    "emotional_support",
    "help",
    "repeat",
    "undo",
)

# Repetição do contexto no input do v2 (peso TF).
CONTEXT_REPEAT_V2 = 3


def vectorize_text(text: str) -> list[float]:
    """Hashed character n-gram embedding (local, no remote dependencies).

    Cada palavra gera um token da palavra inteira e fatias de 3 letras.
    Os tokens são mapeados em ``FEATURE_DIM`` posições e o vetor é
    normalizado. O treino e a inferência usam esta mesma função.
    """
    vec = [0.0] * FEATURE_DIM
    for word in text.lower().split():
        tokens = [f"<{word}>", *(word[i : i + 3] for i in range(max(1, len(word) - 2)))]
        for token in tokens:
            index = int(hashlib.sha256(token.encode()).hexdigest(), 16) % FEATURE_DIM
            vec[index] += 1.0
    norm = math.sqrt(sum(value * value for value in vec))
    return [value / norm for value in vec] if norm else vec


def normalize_text_v2(text: str) -> str:
    """Normalização do SLM v2: lowercase + strip + accent-fold (NFKD)."""
    text = text.lower().strip()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return text


MAX_LOAD_ERROR_CHARS = 500


def classify_slm_load_error(error: str) -> str:
    """Classify a model load failure so fallback reasons stay explicit."""
    lowered = error.lower()
    if any(token in lowered for token in ("locale", "setlocale", "c_locale")):
        return "locale_error"
    return "onnx_error"


class LanguageModule:
    """Módulo de linguagem com SLM local (ONNX) e fallback por regras."""

    INTENT_KEYWORDS: ClassVar[dict[str, list[str]]] = {
        "focus": ["focus", "concentrate", "attention", "study", "work"],
        "relax": ["relax", "calm", "meditate", "rest", "sleep"],
        "write": ["write", "compose", "draft", "author"],
        "read": ["read", "scan", "review", "examine"],
        "calculate": ["calculate", "compute", "math", "solve"],
        "remember": ["remember", "recall", "memorize", "retrieve"],
        "attend": ["attend", "listen", "watch", "observe"],
        "rest": ["rest", "pause", "stop", "break"],
        "idle_observe": ["idle", "observe", "monitor"],
    }

    def __init__(
        self, model_path: str | None = None, model_path_v2: str | None = None
    ) -> None:
        self._session: Any = None  # v1 (hashed features)
        self._session_v2: Any = None  # v2 (Tfidf string input)
        self._model_path = model_path
        self._model_path_v2 = model_path_v2
        self._loaded = False
        self._v2_loaded = False
        self._last_backend = "rules"
        self._last_onnx_confidence: float | None = None
        self._last_fallback_reason: str | None = None
        self._v2_threshold: float = 0.2
        self._v2_fallback_reason: str | None = None
        self._v1_fallback_reason: str | None = None
        self._v2_load_error: str | None = None
        self._v1_load_error: str | None = None
        if model_path_v2 and os.path.exists(model_path_v2) and _ONNX_AVAILABLE:
            self._load_onnx_v2(model_path_v2)
        elif not model_path_v2:
            self._v2_fallback_reason = "model_not_configured"
        elif not os.path.exists(model_path_v2):
            self._v2_fallback_reason = "model_missing"
        else:
            self._v2_fallback_reason = "onnxruntime_missing"
        if model_path and os.path.exists(model_path) and _ONNX_AVAILABLE:
            self._load_onnx(model_path)
        elif not model_path:
            self._v1_fallback_reason = "model_not_configured"
        elif not os.path.exists(model_path):
            self._v1_fallback_reason = "model_missing"
        else:
            self._v1_fallback_reason = "onnxruntime_missing"

    def _load_onnx(self, model_path: str) -> None:
        if not _ONNX_AVAILABLE:
            return  # pragma: no cover - guarded by __init__
        try:
            self._session = ort.InferenceSession(model_path)
            self._loaded = True
            self._v1_fallback_reason = None
            self._v1_load_error = None
        except Exception as exc:  # Fall back to rule-based
            logger.warning("ONNX model load failed, using rule-based fallback: %s", exc)
            self._session = None
            self._loaded = False
            self._v1_fallback_reason = classify_slm_load_error(str(exc))
            self._v1_load_error = str(exc)[:MAX_LOAD_ERROR_CHARS]

    def _load_onnx_v2(self, model_path: str) -> None:
        if not _ONNX_AVAILABLE:
            return  # pragma: no cover - guarded by __init__
        try:
            self._session_v2 = ort.InferenceSession(model_path)
            self._v2_loaded = True
            # Load calibrated threshold from sibling metadata JSON.
            meta_path = Path(model_path).with_name(
                Path(model_path).stem + "_metadata.json"
            )
            if meta_path.is_file():
                try:
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    self._v2_threshold = float(
                        meta.get("default_confidence_threshold", self._v2_threshold)
                    )
                except (ValueError, OSError, json.JSONDecodeError):
                    pass
        except Exception as exc:  # Fall back to v1/rules
            logger.warning("ONNX v2 model load failed, using fallback: %s", exc)
            self._session_v2 = None
            self._v2_loaded = False
            self._v2_fallback_reason = classify_slm_load_error(str(exc))
            self._v2_load_error = str(exc)[:MAX_LOAD_ERROR_CHARS]

    def _rule_based_intent(self, text: str) -> tuple[str, float]:
        text_lower = text.lower()
        best_intent = "idle_observe"
        best_score = 0.0
        for intent, keywords in self.INTENT_KEYWORDS.items():
            matches = sum(1 for kw in keywords if kw in text_lower)
            if matches > 0:
                score = min(matches / len(keywords), 1.0)
                if score > best_score:
                    best_score = score
                    best_intent = intent
        return best_intent, best_score

    def classify_intent(
        self, text: str, context: str | None = None
    ) -> tuple[str, float]:
        """Classify intent locally (ONNX v2 -> v1 -> rule-based fallback).

        O SLM não tem classe de "desconhecido": sem palavra-chave, ele ainda
        escolhe um rótulo com confiança alta. Por isso o ONNX só é usado
        quando as regras encontram ao menos uma palavra-chave e o modelo
        responde com confiança de pelo menos o threshold calibrado.
        """
        rule_intent, rule_confidence = self._rule_based_intent(text)
        self._last_backend = "rules"
        self._last_onnx_confidence = None
        self._last_fallback_reason = (
            None if (self._v2_loaded or self._loaded) else "model_not_loaded"
        )

        # Try v2 (Tfidf string input) first, independent of the keyword gate.
        if self._v2_loaded and self._session_v2 is not None:
            try:
                ctx = context if context else text
                ctx_norm = normalize_text_v2(ctx)
                text_norm = normalize_text_v2(text)
                ctx_part = " ".join([ctx_norm] * CONTEXT_REPEAT_V2)
                input_str = f"{text_norm} {ctx_part}".strip()
                inp = self._session_v2.get_inputs()[0].name
                batch = np.array([[input_str]], dtype=str)
                outputs = self._session_v2.run(None, {inp: batch})
                prob_output = None
                for i, o in enumerate(self._session_v2.get_outputs()):
                    if "prob" in (o.name or "").lower():
                        prob_output = outputs[i]
                        break
                if prob_output is None:
                    prob_output = outputs[-1]
                label_output = outputs[0]
                intent = str(
                    label_output[0] if hasattr(label_output, "__len__") else label_output
                )
                confidence = float(np.max(prob_output))
                self._last_onnx_confidence = confidence
                if confidence < self._v2_threshold:
                    self._last_fallback_reason = "below_threshold"
                else:
                    self._last_backend = "onnx"
                    return intent, confidence
            except Exception:  # Fall back to v1/rules
                logger.warning("ONNX v2 inference failed, using fallback")
                self._last_fallback_reason = "onnx_error"

        if rule_confidence == 0.0:
            self._last_fallback_reason = self._last_fallback_reason or "no_keyword"
            return rule_intent, rule_confidence

        # Try v1 (hashed features).
        if self._loaded and self._session is not None:
            try:
                vec = np.array([vectorize_text(text)], dtype=np.float32)
                input_name = self._session.get_inputs()[0].name
                output = self._session.run(None, {input_name: vec})[0]
                idx = int(output.argmax())
                confidence = float(output[0][idx])
                self._last_onnx_confidence = confidence
                if confidence < ONNX_CONFIDENCE_THRESHOLD:
                    self._last_fallback_reason = "below_threshold"
                    return rule_intent, rule_confidence
                self._last_backend = "onnx"
                return INTENT_LABELS[min(idx, len(INTENT_LABELS) - 1)], confidence
            except Exception:  # Fall back to rule-based
                logger.warning("ONNX inference failed, using rule-based fallback")
                self._last_fallback_reason = "onnx_error"
        return rule_intent, rule_confidence

    def handle_packet(self, packet: CognitivePacket) -> CognitiveResponse:
        """Handle a cognitive packet and produce a response."""
        packet_context = packet.context if isinstance(packet.context, dict) else {}
        context_str = None
        if packet_context:
            # Prefer an explicit context string if present.
            if isinstance(packet_context.get("context"), str):
                context_str = packet_context["context"]
            elif isinstance(packet_context.get("session_state"), str):
                context_str = packet_context["session_state"]
        intent, confidence = self.classify_intent(packet.intent or "", context=context_str)
        metadata: dict[str, Any] = {"intent": intent, "method": self._last_backend}
        # Debug do Neural Research Lab: guarda o que o ONNX disse e por que as
        # regras venceram, sem mudar a decisão.
        if self._last_onnx_confidence is not None:
            metadata["onnx_confidence"] = self._last_onnx_confidence
        if self._last_fallback_reason is not None:
            metadata["fallback_reason"] = self._last_fallback_reason
        return CognitiveResponse(
            source_packet_id=packet.packet_id,
            module_id="language_module",
            content=f"Processed intent: {intent}",
            confidence=confidence,
            metadata=metadata,
        )

    @property
    def is_loaded(self) -> bool:
        return self._loaded or self._v2_loaded

    @property
    def backend(self) -> str:
        """Load-time SLM backend: ``onnx_v2``, ``onnx_v1`` or ``rules``."""
        if self._v2_loaded:
            return "onnx_v2"
        if self._loaded:
            return "onnx_v1"
        return "rules"

    @property
    def fallback_reason(self) -> str | None:
        """Reason the ONNX v2 path is not active (``None`` when active)."""
        if self._v2_loaded:
            return None
        return self._v2_fallback_reason or "model_not_loaded"

    @property
    def load_error(self) -> str | None:
        """Short load error detail for the ONNX v2 path, if any."""
        if self._v2_loaded:
            return None
        return self._v2_load_error

    def subscribe_to_bus(self, bus: Any) -> None:
        """Subscribe to the cognitive bus for LANGUAGE domain."""
        bus.subscribe(CognitiveDomain.LANGUAGE, self.handle_packet)


# Ordem dos rótulos na saída do ONNX (softmax). Derivada do dicionário acima
# para nunca ficar fora de sincronia com as palavras-chave.
INTENT_LABELS = tuple(LanguageModule.INTENT_KEYWORDS)