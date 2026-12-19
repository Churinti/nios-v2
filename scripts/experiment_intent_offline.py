# scripts/experiment_intent_offline.py — experimento offline do SLM de intenções (Fase 2)

"""Experimento offline para decidir se o dataset é separável antes do ONNX.



Usa ``TfidfVectorizer`` (word n-grams) para testar se a granularidade

por palavra resolve as colisões de substring entre intenções adversariais. O split é por ``paraphrase_group``

(``GroupShuffleSplit``) para não vazar paráfrases entre treino e teste.



Uso:

    python scripts/experiment_intent_offline.py

    python scripts/experiment_intent_offline.py --test-size 0.3 --seed 42

"""



# ruff: noqa: E402  (o sys.path precisa ser ajustado antes dos imports de `nios`)

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

SRC_DIR = ROOT / "src"

if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:

    sys.path.insert(0, str(SRC_DIR))



DATA_PATH = ROOT / "data" / "intent_dataset.jsonl"



from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)
from sklearn.model_selection import GroupShuffleSplit


def load_dataset(path: Path) -> list[dict[str, Any]]:

    records: list[dict[str, Any]] = []

    with path.open(encoding="utf-8") as handle:

        for raw_line in handle:
            line = raw_line.strip()
            if line:
                records.append(json.loads(line))

    return records





def build_groups(records: list[dict[str, Any]]) -> list[str]:

    """Grupo de split: paraphrase_group, ou o id para singletons (Type B)."""

    return [str(r.get("paraphrase_group") or r["id"]) for r in records]





def split_by_group(

    records: list[dict[str, Any]], test_size: float, seed: int

) -> tuple[list[int], list[int]]:

    groups = build_groups(records)

    labels = [str(r["intent"]) for r in records]

    splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed)

    train_idx, test_idx = next(

        splitter.split(list(range(len(records))), labels, groups)

    )

    return [int(i) for i in train_idx], [int(i) for i in test_idx]





def reconstruct_boundary_pairs(

    records: list[dict[str, Any]],

) -> dict[int, int]:

    """Mapeia cada registro boundary ao seu par (pelo cross-reference em notes)."""

    boundary_indices = [i for i, r in enumerate(records) if r.get("adversarial_type") == "boundary"]

    partner: dict[int, int] = {}

    for i in boundary_indices:

        ri = records[i]

        for j in boundary_indices:

            if i == j:

                continue

            rj = records[j]

            if rj.get("language") != ri.get("language"):

                continue

            if rj.get("intent") == ri.get("intent"):

                continue

            if ri.get("notes") == f"fronteira com {rj.get('intent')}" and rj.get(

                "notes"

            ) == f"fronteira com {ri.get('intent')}":

                partner[i] = j

                break

    return partner





def report_adversarial(

    records: list[dict[str, Any]],

    test_idx: list[int],

    y_pred: list[str],

) -> None:

    pos_in_test = {idx: pos for pos, idx in enumerate(test_idx)}

    test_set = set(test_idx)



    # ----- Type A (fusion) -----

    fusion_groups: dict[str, list[int]] = defaultdict(list)

    for idx in test_idx:

        rec = records[idx]

        if rec.get("adversarial_type") == "fusion":

            fusion_groups[str(rec.get("paraphrase_group"))].append(idx)



    print()

    print("Fusion pairs (Type A):")

    if not fusion_groups:

        print("  (nenhum adversarial Type A no conjunto de teste)")

    a_total = 0

    a_correct = 0

    a_united = 0

    for group in sorted(fusion_groups):

        idxs = sorted(fusion_groups[group])

        preds = [y_pred[pos_in_test[i]] for i in idxs]

        trues = [str(records[i]["intent"]) for i in idxs]

        all_same = len(set(preds)) == 1

        all_correct = all_same and all(p == t for p, t in zip(preds, trues, strict=True))

        a_total += 1

        if all_same:

            a_united += 1

        if all_correct:

            a_correct += 1

        for i in idxs:

            p = y_pred[pos_in_test[i]]

            t = str(records[i]["intent"])

            mark = "✓" if p == t else "✗"

            print(f'  {group}: "{records[i]["text"]}" → {p} {mark}')

    if a_total:

        print(

            f"  Type A groups: {a_correct}/{a_total} fully correct "

            f"({100.0 * a_correct / a_total:.1f}%), "

            f"united: {a_united}/{a_total} ({100.0 * a_united / a_total:.1f}%)"

        )



    # ----- Type B (boundary) -----

    partner = reconstruct_boundary_pairs(records)

    seen_pairs: set[frozenset[int]] = set()

    pairs_in_test: list[tuple[int, int]] = []

    for idx in test_idx:

        if records[idx].get("adversarial_type") != "boundary":

            continue

        j = partner.get(idx)

        if j is None:

            continue

        key = frozenset((idx, j))

        if key in seen_pairs:

            continue

        seen_pairs.add(key)

        pairs_in_test.append((idx, j))

    pairs_in_test.sort(

        key=lambda p: (
            str(records[p[0]].get("language")),
            str(records[p[0]].get("intent")),
            str(records[p[0]].get("text")),
        )

    )



    print()

    print("Boundary pairs (Type B):")

    boundary_test_idxs = [i for i in test_idx if records[i].get("adversarial_type") == "boundary"]

    if not boundary_test_idxs:

        print("  (nenhum adversarial Type B no conjunto de teste)")

    b_total = 0

    b_correct = 0

    for i, j in pairs_in_test:

        a_intent = str(records[i]["intent"])

        b_intent = str(records[j]["intent"])

        pair_key = f"{sorted([a_intent, b_intent])[0]}_vs_{sorted([a_intent, b_intent])[1]}"

        for idx in (i, j):

            if idx not in test_set:

                continue

            p = y_pred[pos_in_test[idx]]

            t = str(records[idx]["intent"])

            mark = "✓" if p == t else "✗"

            print(f'  {pair_key}: "{records[idx]["text"]}" → {p} {mark}')

        if j in test_set:

            b_total += 1

            pi = y_pred[pos_in_test[i]]

            pj = y_pred[pos_in_test[j]]

            ti = str(records[i]["intent"])

            tj = str(records[j]["intent"])

            if pi == ti and pj == tj:

                b_correct += 1

    if b_total:

        print(

            f"  Type B pairs (ambos no teste): {b_correct}/{b_total} fully correct "

            f"({100.0 * b_correct / b_total:.1f}%)"

        )

    b_indiv_total = len(boundary_test_idxs)

    b_indiv_correct = sum(

        1 for i in boundary_test_idxs if y_pred[pos_in_test[i]] == str(records[i]["intent"])

    )

    if b_indiv_total:

        print(

            f"  Type B registros individuais no teste: {b_indiv_correct}/{b_indiv_total} corretos "

            f"({100.0 * b_indiv_correct / b_indiv_total:.1f}%)"

        )





def _normalize(text: str) -> str:
    text = text.lower().strip()
    text = unicodedata.normalize("NFKD", text)
    text = "".join(ch for ch in text if not unicodedata.combining(ch))
    return text


def _build_input(rec: dict[str, Any], repeat: int) -> str:
    text = _normalize(str(rec.get("text", "")))
    ctx = _normalize(str(rec.get("context", "") or rec.get("text", "")))
    ctx_part = " ".join([ctx] * max(1, repeat)) if ctx else ""
    return f"{text} {ctx_part}".strip()


def run_experiment(
    records: list[dict[str, Any]], train_idx: list[int], test_idx: list[int],
    context_repeat: int = 1,
) -> None:
    x_train = [_build_input(records[i], context_repeat) for i in train_idx]
    y_train = [str(records[i]["intent"]) for i in train_idx]
    x_test = [_build_input(records[i], context_repeat) for i in test_idx]
    y_test = [str(records[i]["intent"]) for i in test_idx]



    vectorizer = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2)

    x_train_vec = vectorizer.fit_transform(x_train)

    x_test_vec = vectorizer.transform(x_test)



    clf = LogisticRegression(max_iter=1000, class_weight="balanced")

    clf.fit(x_train_vec, y_train)

    y_pred = [str(p) for p in clf.predict(x_test_vec)]



    print()

    print(f"Vectorizer vocab size: {len(vectorizer.vocabulary_)}")

    print(f"Train: {len(train_idx)} registros | Test: {len(test_idx)} registros")

    print()

    print(f"Global accuracy: {accuracy_score(y_test, y_pred):.3f}")

    print()

    print("Classification report:")

    print(classification_report(y_test, y_pred, zero_division=0))



    labels = sorted(set(y_train) | set(y_test))

    cm = confusion_matrix(y_test, y_pred, labels=labels)

    print("Confusion matrix (rows=true, cols=pred):")

    header = "  " + " ".join(f"{lbl[:6]:>6s}" for lbl in labels)

    print(header)

    for row_label, row in zip(labels, cm, strict=True):

        print(f"  {row_label[:6]:>6s} " + " ".join(f"{v:6d}" for v in row))



    report_adversarial(records, test_idx, y_pred)





def _fit_predict(
    records: list[dict[str, Any]], train_idx: list[int], predict_idx: list[int],
    context_repeat: int = 1,
) -> list[str]:
    x_train = [_build_input(records[i], context_repeat) for i in train_idx]
    y_train = [str(records[i]["intent"]) for i in train_idx]
    x_pred = [_build_input(records[i], context_repeat) for i in predict_idx]
    vectorizer = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=2)
    try:
        x_train_vec = vectorizer.fit_transform(x_train)
        x_pred_vec = vectorizer.transform(x_pred)
    except ValueError:
        # min_df pode zerar o vocabulário em subconjuntos pequenos.
        vectorizer = TfidfVectorizer(analyzer="word", ngram_range=(1, 2), min_df=1)
        x_train_vec = vectorizer.fit_transform(x_train)
        x_pred_vec = vectorizer.transform(x_pred)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced")
    clf.fit(x_train_vec, y_train)
    return [str(p) for p in clf.predict(x_pred_vec)]


def evaluate_adversarial_loo(
    records: list[dict[str, Any]], context_repeat: int = 1
) -> None:
    """Avalia cada grupo adversarial fora do treino (leave-one-group-out).

    Cobre todos os adversariais, independentemente do split principal, e dá
    a métrica decisiva para Type A (união) e Type B (separação).
    """
    all_indices = list(range(len(records)))

    # Fusion: cada paraphrase_group é um grupo de holdout.
    fusion_group_to_indices: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        if r.get("adversarial_type") == "fusion" and r.get("paraphrase_group"):
            fusion_group_to_indices[str(r["paraphrase_group"])].append(i)

    print()
    print("=" * 72)
    print("Avaliação adversarial leave-one-group-out (cobertura completa)")
    print("=" * 72)

    print()
    print("Fusion (Type A) — LOO:")
    a_total = 0
    a_correct = 0
    a_united = 0
    for group in sorted(fusion_group_to_indices):
        holdout = fusion_group_to_indices[group]
        train_idx = [i for i in all_indices if i not in set(holdout)]
        preds = _fit_predict(records, train_idx, holdout, context_repeat)
        trues = [str(records[i]["intent"]) for i in holdout]
        all_same = len(set(preds)) == 1
        all_correct = all_same and all(p == t for p, t in zip(preds, trues, strict=True))
        a_total += 1
        if all_same:
            a_united += 1
        if all_correct:
            a_correct += 1
        for i in sorted(holdout):
            idx_in_holdout = holdout.index(i)
            p = preds[idx_in_holdout]
            t = str(records[i]["intent"])
            mark = "✓" if p == t else "✗"
            print(f'  {group}: "{records[i]["text"]}" → {p} {mark}')
    if a_total:
        print(
            f"  Type A groups: {a_correct}/{a_total} fully correct "
            f"({100.0 * a_correct / a_total:.1f}%), "
            f"united: {a_united}/{a_total} ({100.0 * a_united / a_total:.1f}%)"
        )

    # Boundary: cada registro é seu próprio grupo (id).
    boundary_indices = [i for i, r in enumerate(records) if r.get("adversarial_type") == "boundary"]
    partner = reconstruct_boundary_pairs(records)
    print()
    print("Boundary (Type B) — LOO:")
    # agrupar por par para imprimir junto
    seen_pairs: set[frozenset[int]] = set()
    pairs: list[tuple[int, int]] = []
    for i in boundary_indices:
        j = partner.get(i)
        if j is None:
            continue
        key = frozenset((i, j))
        if key in seen_pairs:
            continue
        seen_pairs.add(key)
        pairs.append((i, j))
    pairs.sort(
        key=lambda p: (
            str(records[p[0]].get("language")),
            str(records[p[0]].get("intent")),
            str(records[p[0]].get("text")),
        )
    )

    b_total = 0
    b_correct = 0
    b_indiv_total = 0
    b_indiv_correct = 0
    # Precompute predictions per boundary record via individual LOO.
    pred_cache: dict[int, str] = {}
    for i in boundary_indices:
        holdout = [i]
        train_idx = [x for x in all_indices if x != i]
        pred_cache[i] = _fit_predict(records, train_idx, holdout, context_repeat)[0]
        b_indiv_total += 1
        if pred_cache[i] == str(records[i]["intent"]):
            b_indiv_correct += 1

    for i, j in pairs:
        a_intent = str(records[i]["intent"])
        b_intent = str(records[j]["intent"])
        pair_key = f"{sorted([a_intent, b_intent])[0]}_vs_{sorted([a_intent, b_intent])[1]}"
        for idx in (i, j):
            p = pred_cache[idx]
            t = str(records[idx]["intent"])
            mark = "✓" if p == t else "✗"
            print(f'  {pair_key}: "{records[idx]["text"]}" → {p} {mark}')
        b_total += 1
        pi_ok = pred_cache[i] == str(records[i]["intent"])
        pj_ok = pred_cache[j] == str(records[j]["intent"])
        if pi_ok and pj_ok:
            b_correct += 1
    if b_total:
        print(
            f"  Type B pairs: {b_correct}/{b_total} fully correct "
            f"({100.0 * b_correct / b_total:.1f}%)"
        )
    if b_indiv_total:
        print(
            f"  Type B registros individuais: {b_indiv_correct}/{b_indiv_total} corretos "
            f"({100.0 * b_indiv_correct / b_indiv_total:.1f}%)"
        )


def main(argv: list[str] | None = None) -> int:

    parser = argparse.ArgumentParser(description="Experimento offline de intenções (Fase 2).")

    parser.add_argument("--data", type=Path, default=DATA_PATH, help="arquivo JSONL do dataset")

    parser.add_argument("--test-size", type=float, default=0.3, help="fração de teste")

    parser.add_argument("--seed", type=int, default=42, help="random_state do split")
    parser.add_argument("--skip-loo", action="store_true", help="pula a avaliação LOO dos adversariais")
    parser.add_argument(
        "--context-repeat",
        type=int,
        default=1,
        help="repete o token de contexto N vezes no input (peso TF)",
    )
    args = parser.parse_args(argv)



    if not args.data.is_file():

        print(f"arquivo não encontrado: {args.data}")

        return 1



    records = load_dataset(args.data)

    print(f"Dataset: {len(records)} registros")



    train_idx, test_idx = split_by_group(records, args.test_size, args.seed)
    groups = build_groups(records)
    train_groups = {groups[i] for i in train_idx}
    test_groups = {groups[i] for i in test_idx}
    print(f"Groups: {len(set(groups))} (train groups: {len(train_groups)}, "
          f"test groups: {len(test_groups)})")

    run_experiment(records, train_idx, test_idx, args.context_repeat)

    if not args.skip_loo:
        evaluate_adversarial_loo(records, args.context_repeat)
    return 0





if __name__ == "__main__":

    raise SystemExit(main())

