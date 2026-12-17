# scripts/train_language_slm.py — treino e exportação do SLM de intenções
"""Treina o SLM local de intenções e exporta ``models/language_slm.onnx``.

O ``run.bat`` (opção 7) chama este script. Ele usa a mesma representação de
texto da inferência (``nios.modules.language.vectorize_text``), treina um MLP
pequeno com ``scikit-learn`` e exporta o grafo ONNX
(Gemm -> Relu -> Gemm -> Softmax), que é o que a inferência do painel consome.

Uso:
    python scripts/train_language_slm.py [--output models/language_slm.onnx]
"""

# ruff: noqa: E402  (o sys.path precisa ser ajustado antes dos imports de `nios`)
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

from nios.modules.language import FEATURE_DIM, INTENT_LABELS, LanguageModule, vectorize_text

DEFAULT_OUTPUT = ROOT / "models" / "language_slm.onnx"
ONNX_OPSET = 17
ONNX_IR_VERSION = 10
RANDOM_STATE = 0
HIDDEN_UNITS = 64
# Palavras de contexto que aparecem nas frases de treino.
CONTEXT_WORDS = ("please", "i", "want", "to")


def build_dataset() -> tuple[np.ndarray, np.ndarray]:
    """Monta pares (texto, índice do intent) a partir das palavras-chave."""
    samples: list[str] = []
    labels: list[int] = []
    for index, label in enumerate(INTENT_LABELS):
        keywords = LanguageModule.INTENT_KEYWORDS[label]
        for keyword in keywords:
            samples.append(keyword)
            labels.append(index)
            for word in CONTEXT_WORDS:
                samples.append(f"{word} {keyword}")
                labels.append(index)
        for position, first in enumerate(keywords):
            for second in keywords[position + 1 :]:
                samples.append(f"{first} {second}")
                labels.append(index)

    features = np.array([vectorize_text(text) for text in samples], dtype=np.float32)
    return features, np.array(labels, dtype=np.int64)


def train(
    features: np.ndarray, labels: np.ndarray
) -> tuple[MLPClassifier, np.ndarray, np.ndarray]:
    """Treina o MLP e devolve o modelo com o conjunto de teste separado."""
    x_train, x_test, y_train, y_test = train_test_split(
        features, labels, test_size=0.25, random_state=RANDOM_STATE, stratify=labels
    )
    model = MLPClassifier(
        hidden_layer_sizes=(HIDDEN_UNITS,),
        max_iter=3000,
        random_state=RANDOM_STATE,
    )
    model.fit(x_train, y_train)
    return model, x_test, y_test


def export_onnx(model: MLPClassifier, output_path: Path) -> None:
    """Exporta o MLP treinado para ONNX sem depender de conversores externos."""
    weights_in = model.coefs_[0].astype(np.float32)
    bias_in = model.intercepts_[0].astype(np.float32)
    weights_out = model.coefs_[1].astype(np.float32)
    bias_out = model.intercepts_[1].astype(np.float32)

    initializers = [
        numpy_helper.from_array(weights_in, "w_hidden"),
        numpy_helper.from_array(bias_in, "b_hidden"),
        numpy_helper.from_array(weights_out, "w_output"),
        numpy_helper.from_array(bias_out, "b_output"),
    ]
    # Os pesos do sklearn já têm o formato (entrada, saída) que o Gemm espera.
    nodes = [
        helper.make_node("Gemm", ["features", "w_hidden", "b_hidden"], ["hidden"]),
        helper.make_node("Relu", ["hidden"], ["activation"]),
        helper.make_node("Gemm", ["activation", "w_output", "b_output"], ["logits"]),
        helper.make_node("Softmax", ["logits"], ["probabilities"], axis=1),
    ]
    graph = helper.make_graph(
        nodes,
        "language_slm_intent",
        [helper.make_tensor_value_info("features", TensorProto.FLOAT, [None, FEATURE_DIM])],
        [
            helper.make_tensor_value_info(
                "probabilities", TensorProto.FLOAT, [None, len(INTENT_LABELS)]
            )
        ],
        initializers,
    )
    onnx_model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", ONNX_OPSET)])
    onnx_model.ir_version = ONNX_IR_VERSION
    onnx_model.doc_string = "NIOS language SLM: hashed character n-grams -> intents"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(onnx_model, str(output_path))


def verify_onnx(output_path: Path, features: np.ndarray, labels: np.ndarray) -> float:
    """Confere o artefato com onnxruntime e devolve a acurácia medida."""
    import onnxruntime as ort  # noqa: PLC0415 - só o script de treino precisa

    options = ort.SessionOptions()
    options.log_severity_level = 3
    session = ort.InferenceSession(
        str(output_path), options, providers=["CPUExecutionProvider"]
    )
    input_name = session.get_inputs()[0].name
    probabilities = session.run(None, {input_name: features})[0]
    predictions = probabilities.argmax(axis=1)
    return float((predictions == labels).mean())


def main() -> int:
    parser = argparse.ArgumentParser(description="Treina e exporta o SLM de intenções do NIOS.")
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT, help="arquivo .onnx de saída"
    )
    args = parser.parse_args()

    features, labels = build_dataset()
    print(
        f"[1/3] Dataset: {features.shape[0]} amostras, "
        f"{FEATURE_DIM} features, {len(INTENT_LABELS)} intents"
    )

    model, x_test, y_test = train(features, labels)
    accuracy = float(model.score(x_test, y_test))
    print(f"[2/3] MLP treinado — acurácia no conjunto de teste: {accuracy:.2%}")

    export_onnx(model, args.output)
    size_kb = args.output.stat().st_size / 1024
    print(f"[3/3] Modelo exportado: {args.output} ({size_kb:.1f} KB)")

    onnx_accuracy = verify_onnx(args.output, x_test, y_test)
    print(f"      Acurácia do ONNX no conjunto de teste: {onnx_accuracy:.2%}")

    module = LanguageModule(model_path=str(args.output))
    if not module.is_loaded:
        print("[ERRO] O LanguageModule não conseguiu carregar o modelo exportado.")
        return 1
    intent, confidence = module.classify_intent("i want to focus and study")
    print(f"      Inferência de teste: 'i want to focus and study' -> {intent} ({confidence:.2f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
