# scripts/train_language_slm_v2.py — treino e exportação do SLM de intenções v2 (Fase 3)
"""Treina o SLM v2 de intenções a partir do dataset curado e exporta ONNX.

Usa ``TfidfVectorizer(analyzer="word", ngram_range=(1,2))`` + ``LogisticRegression``,
com entrada string crua (vetorização interna no artefato). O contexto é repetido
3 vezes no input para dar peso ao token de contexto (resolve "start again").

Uso:
    python scripts/train_language_slm_v2.py
    python scripts/train_language_slm_v2.py --out models/language_slm_v2.onnx
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

DATA_PATH = ROOT / "data" / "intent_dataset.jsonl"
DEFAULT_OUT = ROOT / "models" / "language_slm_v2.onnx"
DEFAULT_REPORT = ROOT / "reports" / "model_language_slm_v2.json"
DEFAULT_META = ROOT / "models" / "language_slm_v2_metadata.json"

CONTEXT_REPEAT = 3
RANDOM_STATE = 42
TEST_SIZE = 0.25


def _normalize(text: str) -> str:
    text = text.lower().strip()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return text


def _build_input(record: dict[str, Any], repeat: int = CONTEXT_REPEAT) -> str:
    text = _normalize(str(record["text"]))
    context = _normalize(str(record.get("context") or record["text"]))
    ctx_part = " ".join([context] * max(1, repeat))
    return f"{text} {ctx_part}".strip()


def load_dataset(path: Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.strip()
            if line:
                records.append(json.loads(line))
    return records


def build_xy(records: list[dict[str, Any]]) -> tuple[list[str], list[str]]:
    x = [_build_input(r) for r in records]
    y = [str(r["intent"]) for r in records]
    return x, y


def train_pipeline(
    x_train: list[str], y_train: list[str]
) -> Pipeline:
    pipeline = Pipeline(
        [
            ("tfidf", TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2)),
            ("lr", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    )
    pipeline.fit(x_train, y_train)
    return pipeline


def calibrate_threshold(pipeline: Pipeline, x_val: list[str], y_val: list[str]) -> float:
    proba = pipeline.predict_proba(x_val)
    classes = list(pipeline.classes_)
    y_idx = np.array([classes.index(str(lbl)) for lbl in y_val])
    pred_idx = proba.argmax(axis=1)
    correct = pred_idx == y_idx
    if not correct.any():
        return 0.25
    conf = proba.max(axis=1)[correct]
    # 5th percentile of correct confidences, floored at 0.2 (guard 'start again' conf ~0.25).
    thr = float(np.percentile(conf, 5))
    return max(0.2, round(thr, 3))


def export_onnx(pipeline: Pipeline, output_path: Path) -> None:
    from skl2onnx import convert_sklearn
    from skl2onnx.common.data_types import StringTensorType

    initial_type = [("text", StringTensorType([None, 1]))]
    onnx_model = convert_sklearn(
        pipeline,
        initial_types=initial_type,
        target_opset=17,
        options={"zipmap": False},
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(onnx_model.SerializeToString())


def verify_parity(
    pipeline: Pipeline, session: Any, samples: list[str]
) -> float:
    inp = session.get_inputs()[0].name
    # find probabilities output
    prob_name = None
    for o in session.get_outputs():
        if "prob" in o.name.lower():
            prob_name = o.name
            break
    if prob_name is None:
        prob_name = session.get_outputs()[-1].name

    sklearn_pred = list(pipeline.predict(samples))
    onnx_pred: list[str] = []
    batch = np.array([[s] for s in samples], dtype=str)
    outputs = session.run([prob_name], {inp: batch})[0]
    for row in outputs:
        # map argmax to class via pipeline classes
        onnx_pred.append(str(pipeline.classes_[int(np.argmax(row))]))

    agreement = float(np.mean(np.array(sklearn_pred) == np.array(onnx_pred)))
    return agreement


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Treina e exporta o SLM de intenções v2.")
    parser.add_argument("--data", type=Path, default=DATA_PATH, help="arquivo JSONL do dataset")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT, help="arquivo .onnx de saída")
    parser.add_argument("--report", type=Path, default=DEFAULT_REPORT, help="relatório JSON")
    parser.add_argument("--meta", type=Path, default=DEFAULT_META, help="metadata JSON")
    args = parser.parse_args(argv)

    if not args.data.is_file():
        print(f"arquivo não encontrado: {args.data}")
        return 1

    records = load_dataset(args.data)
    print(f"Dataset: {len(records)} registros")

    x, y = build_xy(records)
    x_train, x_val, y_train, y_val = train_test_split(
        x, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Train: {len(x_train)} | Val: {len(x_val)}")

    pipeline = train_pipeline(x_train, y_train)
    val_acc = float(pipeline.score(x_val, y_val))
    print(f"Acurácia (validação): {val_acc:.4f}")

    threshold = calibrate_threshold(pipeline, x_val, y_val)
    print(f"Threshold calibrado: {threshold}")

    export_onnx(pipeline, args.out)
    size_kb = args.out.stat().st_size / 1024
    print(f"Modelo exportado: {args.out} ({size_kb:.1f} KB)")

    # Paridade por-entrada nos pares adversariais.
    import onnxruntime as ort

    session = ort.InferenceSession(str(args.out), providers=["CPUExecutionProvider"])
    # adversarial samples
    adv_samples = []
    for r in records:
        if r.get("adversarial_type") in ("fusion", "boundary"):
            adv_samples.append(_build_input(r))
    # dedup
    adv_samples = list(dict.fromkeys(adv_samples))
    agreement = verify_parity(pipeline, session, adv_samples)
    print(f"Paridade ONNX/sklearn (adversariais): {agreement:.4f}")

    # Guard: start again with context -> resume
    guard_input = "start again " + " ".join(["session_paused"] * CONTEXT_REPEAT)
    guard_pred = str(pipeline.predict([guard_input])[0])
    guard_conf = float(pipeline.predict_proba([guard_input]).max())
    print(f"Guard 'start again': {guard_pred} (conf {guard_conf:.3f})")

    labels = [str(c) for c in pipeline.classes_]
    metadata = {
        "version": "language_slm_v2",
        "input": "str \"text + ' ' + context (repeated x3)\"",
        "context_repeat": CONTEXT_REPEAT,
        "vectorizer": "TfidfVectorizer(analyzer='word', ngram_range=(1,2), min_df=2)",
        "classifier": "LogisticRegression(max_iter=1000, class_weight='balanced')",
        "preprocessing": "lowercase + strip + accent-fold (NFKD) — replicar EXATAMENTE no runtime",
        "labels": ",".join(labels),
        "num_labels": len(labels),
        "default_confidence_threshold": threshold,
        "val_accuracy": round(val_acc, 4),
        "parity_adversarial": round(agreement, 4),
        "context_token_example": "session_paused (resume), idle_context (rest)",
    }
    args.meta.parent.mkdir(parents=True, exist_ok=True)
    args.meta.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Metadata: {args.meta}")

    report = {
        "model": str(args.out.as_posix()),
        "version": "language_slm_v2",
        "records": len(records),
        "val_accuracy": val_acc,
        "threshold": threshold,
        "parity_adversarial": agreement,
        "guard_start_again": guard_pred,
        "guard_confidence": guard_conf,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Relatório: {args.report}")

    if agreement < 1.0:
        print("[AVISO] Paridade < 1.0 — verificar export.")
    if guard_pred != "resume":
        print("[ERRO] Guard 'start again' falhou.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
