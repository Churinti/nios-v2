"""Language module v2.0 - Local SLM with ONNX Runtime and rule-based fallback."""

from __future__ import annotations

import hashlib
import logging
import math
import os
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

    def __init__(self, model_path: str | None = None) -> None:
        self._session: Any = None
        self._model_path = model_path
        self._loaded = False
        self._last_backend = "rules"
        self._last_onnx_confidence: float | None = None
        self._last_fallback_reason: str | None = None
        if model_path and os.path.exists(model_path) and _ONNX_AVAILABLE:
            self._load_onnx(model_path)

    def _load_onnx(self, model_path: str) -> None:
        if not _ONNX_AVAILABLE:
            return
        try:
            self._session = ort.InferenceSession(model_path)
            self._loaded = True
        except Exception:  # Fall back to rule-based
            logger.warning("ONNX model load failed, using rule-based fallback")
            self._session = None
            self._loaded = False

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

    def classify_intent(self, text: str) -> tuple[str, float]:
        """Classify intent locally (ONNX or rule-based fallback).

        O SLM não tem classe de "desconhecido": sem palavra-chave, ele ainda
        escolhe um rótulo com confiança alta. Por isso o ONNX só é usado
        quando as regras encontram ao menos uma palavra-chave e o modelo
        responde com confiança de pelo menos ``ONNX_CONFIDENCE_THRESHOLD``.
        """
        rule_intent, rule_confidence = self._rule_based_intent(text)
        self._last_backend = "rules"
        self._last_onnx_confidence = None
        self._last_fallback_reason = None if self._loaded else "model_not_loaded"
        if rule_confidence == 0.0:
            self._last_fallback_reason = self._last_fallback_reason or "no_keyword"
            return rule_intent, rule_confidence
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
        intent, confidence = self.classify_intent(packet.intent or "")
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
        return self._loaded

    def subscribe_to_bus(self, bus: Any) -> None:
        """Subscribe to the cognitive bus for LANGUAGE domain."""
        bus.subscribe(CognitiveDomain.LANGUAGE, self.handle_packet)


# Ordem dos rótulos na saída do ONNX (softmax). Derivada do dicionário acima
# para nunca ficar fora de sincronia com as palavras-chave.
INTENT_LABELS = tuple(LanguageModule.INTENT_KEYWORDS)