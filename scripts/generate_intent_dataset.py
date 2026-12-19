# scripts/generate_intent_dataset.py — geração do dataset de intenções (Fase 1 do SLM)
"""Gera ``data/intent_dataset.jsonl`` para o upgrade do Language SLM.

Fase 1 (dados): produz um dataset curado + template + adversarial de intenções
atômicas (domain -> intent), seguindo o schema em ``data/intent_schema.json``.

Uso:
    python scripts/generate_intent_dataset.py
    python scripts/generate_intent_dataset.py --validate
    python scripts/generate_intent_dataset.py --stats
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT / "src"
if SRC_DIR.is_dir() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

DATA_DIR = ROOT / "data"
OUTPUT_PATH = DATA_DIR / "intent_dataset.jsonl"
SCHEMA_PATH = DATA_DIR / "intent_schema.json"

TARGET_PER_LANG = 30  # ~60 por classe no total (en + pt)

INTENT_DOMAIN: dict[str, str] = {
    "move_left": "motor_control",
    "move_right": "motor_control",
    "move_up": "motor_control",
    "move_down": "motor_control",
    "select": "motor_control",
    "cancel": "motor_control",
    "enter_rest_state": "state_management",
    "abort": "state_management",
    "resume": "state_management",
    "maintain_state": "state_management",
    "query_knowledge": "communication",
    "emotional_support": "communication",
    "help": "system",
    "repeat": "system",
    "undo": "system",
}

VALID_INTENTS = tuple(INTENT_DOMAIN.keys())
LANGUAGES = ("en", "pt")


@dataclass
class Example:
    id: str
    domain: str
    intent: str
    text: str
    language: str
    source: str
    adversarial_type: str | None
    paraphrase_group: str | None
    context: str
    notes: str | None


def _record(
    intent: str,
    language: str,
    text: str,
    source: str,
    adversarial_type: str | None = None,
    paraphrase_group: str | None = None,
    notes: str | None = None,
    context: str | None = None,
) -> Example:
    domain = INTENT_DOMAIN[intent]
    resolved_context = (context or text).strip()
    return Example(
        id="",  # preenchido depois
        domain=domain,
        intent=intent,
        text=text.strip(),
        language=language,
        source=source,
        adversarial_type=adversarial_type,
        paraphrase_group=paraphrase_group,
        context=resolved_context,
        notes=notes,
    )


# ---------------------------------------------------------------------------
# Seeds curados (base). ~6-8 por intent por idioma.
# ---------------------------------------------------------------------------

SEEDS: dict[str, dict[str, list[str]]] = {
    "move_left": {
        "en": ["move left", "go left", "shift left", "to the left", "leftwards", "slide left"],
        "pt": ["mova para a esquerda", "vá para a esquerda", "para a esquerda", "esquerda", "deslize para a esquerda"],
    },
    "move_right": {
        "en": ["move right", "go right", "shift right", "to the right", "rightwards", "slide right"],
        "pt": ["mova para a direita", "vá para a direita", "para a direita", "direita", "deslize para a direita"],
    },
    "move_up": {
        "en": ["move up", "go up", "shift up", "upwards", "move upward"],
        "pt": ["mova para cima", "vá para cima", "para cima", "cima", "suba"],
    },
    "move_down": {
        "en": ["move down", "go down", "shift down", "downwards", "move downward"],
        "pt": ["mova para baixo", "vá para baixo", "para baixo", "baixo", "desça"],
    },
    "select": {
        "en": ["select", "choose", "pick", "confirm", "ok", "yes"],
        "pt": ["selecione", "escolha", "confirme", "ok", "sim", "aceitar"],
    },
    "cancel": {
        "en": ["cancel", "abort selection", "never mind", "forget it", "back"],
        "pt": ["cancelar", "desistir", "deixa pra lá", "voltar", "esquece"],
    },
    "enter_rest_state": {
        "en": ["rest", "relax", "take a break", "rest a bit", "calm down", "unwind", "settle down", "pause and rest", "stay calm", "just be calm", "settle", "just settle", "settle in", "chill", "chill out", "peace", "peaceful", "take it easy"],
        "pt": ["descanse", "relaxe", "tire um descanso", "descanse um pouco", "acalme-se", "repouse", "pare e descanse", "fique calmo", "fique tranquilo", "tranquilo", "paz", "fique em paz", "relaxe um pouco"],
    },
    "abort": {
        "en": ["stop", "halt", "abort", "cease", "end now", "terminate"],
        "pt": ["pare", "interrompa", "abortar", "cessar", "termine agora", "finalize"],
    },
    "resume": {
        "en": ["resume", "restart", "continue after pause", "start again", "go back"],
        "pt": ["retomar", "reiniciar", "voltar a funcionar", "começar de novo", "prosseguir"],
    },
    "maintain_state": {
        "en": ["don't stop", "keep going", "continue", "stay the course", "hold on"],
        "pt": ["não pare", "continue", "siga em frente", "mantenha", "prossiga"],
    },
    "query_knowledge": {
        "en": ["what is", "explain", "tell me about", "how does", "define", "what are"],
        "pt": ["o que é", "explique", "me fale sobre", "como funciona", "defina", "o que são"],
    },
    "emotional_support": {
        "en": ["i feel sad", "i am anxious", "comfort me", "i need support", "i'm stressed"],
        "pt": ["estou triste", "estou ansioso", "me conforta", "preciso de apoio", "estou estressado"],
    },
    "help": {
        "en": ["help", "assist", "i need help", "support", "guide me"],
        "pt": ["ajuda", "ajude", "preciso de ajuda", "suporte", "me guie"],
    },
    "repeat": {
        "en": ["repeat", "say again", "again", "once more", "replay"],
        "pt": ["repita", "diga de novo", "de novo", "mais uma vez", "reproduza"],
    },
    "undo": {
        "en": ["undo", "revert", "go back", "cancel last", "restore"],
        "pt": ["desfazer", "reverter", "voltar", "cancelar último", "restaurar"],
    },
}

# ---------------------------------------------------------------------------
# Transformações de template.
# ---------------------------------------------------------------------------

PERSON_PREFIXES: dict[str, list[str]] = {
    "en": ["", "please ", "i want to ", "can you ", "could you "],
    "pt": ["", "por favor ", "eu quero ", "pode ", "você pode "],
}

ADVERBS: dict[str, list[str]] = {
    "en": ["quickly", "slowly", "now", "a bit", "right now"],
    "pt": ["rápido", "devagar", "agora", "um pouco", "já"],
}

SYNONYMS: dict[str, dict[str, list[str]]] = {
    "en": {
        "move": ["shift", "go"],
        "go": ["move"],
        "left": ["to the left"],
        "right": ["to the right"],
        "stop": ["halt"],
        "rest": ["relax"],
        "relax": ["rest"],
        "select": ["choose", "pick"],
        "help": ["assist"],
        "repeat": ["again"],
    },
    "pt": {
        "mova": ["vá", "deslize"],
        "vá": ["mova"],
        "esquerda": ["para a esquerda"],
        "direita": ["para a direita"],
        "pare": ["interrompa"],
        "descanse": ["relaxe"],
        "relaxe": ["descanse"],
        "selecione": ["escolha"],
        "ajuda": ["suporte"],
        "repita": ["de novo"],
    },
}


def _person_variants(phrase: str, language: str) -> list[str]:
    out: list[str] = []
    for prefix in PERSON_PREFIXES[language]:
        candidate = (prefix + phrase).strip()
        if candidate != phrase:
            out.append(candidate)
    return out


def _adverb_variants(phrase: str, language: str) -> list[str]:
    out: list[str] = []
    for adv in ADVERBS[language]:
        out.append(f"{phrase} {adv}")
    return out


def _verb_swap_variants(phrase: str, language: str) -> list[str]:
    out: list[str] = []
    words = phrase.split()
    synonym_map = SYNONYMS[language]
    for index, word in enumerate(words):
        for synonym in synonym_map.get(word.lower(), []):
            new_words = list(words)
            new_words[index] = synonym
            out.append(" ".join(new_words))
    return out


def generate_template_variants(
    intent: str, language: str, seeds: list[str], target: int
) -> list[Example]:
    """Gera variantes por template até atingir ``target`` exemplos."""
    seen: set[str] = {s.lower().strip() for s in seeds}
    collected: list[Example] = []
    transforms = (_person_variants, _adverb_variants, _verb_swap_variants)
    for seed in seeds:
        for transform in transforms:
            for variant in transform(seed, language):
                key = variant.lower().strip()
                if key and key not in seen and len(collected) < target:
                    seen.add(key)
                    collected.append(
                        _record(intent, language, variant, "template", None, None)
                    )
    # Se ainda faltar, repete com combinação simples (prefixo + advérbio).
    if len(collected) < target:
        for seed in seeds:
            for prefix in PERSON_PREFIXES[language]:
                for adv in ADVERBS[language]:
                    variant = f"{prefix}{seed} {adv}".strip()
                    key = variant.lower()
                    if key not in seen and len(collected) < target:
                        seen.add(key)
                        collected.append(
                            _record(intent, language, variant, "template", None, None)
                        )
            if len(collected) >= target:
                break
    return collected[:target]


# ---------------------------------------------------------------------------
# Adversariais.
# ---------------------------------------------------------------------------

def fusion_group_name(domain: str, intent: str, language: str, seq: int) -> str:
    return f"{domain}.{intent}.{language}.{seq:02d}"


def make_fusion_adversarials(
    intent: str, language: str, groups: list[list[str]], start_seq: int = 2
) -> list[Example]:
    """Cria pares/grupos de fusão (lexicalmente distantes, mesma intenção)."""
    domain = INTENT_DOMAIN[intent]
    out: list[Example] = []
    seq = start_seq
    for group in groups:
        gname = fusion_group_name(domain, intent, language, seq)
        for phrase in group:
            out.append(
                _record(
                    intent,
                    language,
                    phrase,
                    "adversarial",
                    "fusion",
                    gname,
                    "par adversarial de fusão",
                )
            )
        seq += 1
    return out


def make_boundary_pairs(
    language: str, pairs: list[tuple[str, str, str, str]]
) -> list[Example]:
    """Cria pares de fronteira (lexicalmente próximos, intenções distintas).

    ``pairs``: lista de (intent_a, phrase_a, intent_b, phrase_b).
    """
    out: list[Example] = []
    for intent_a, phrase_a, intent_b, phrase_b in pairs:
        out.append(
            _record(
                intent_a,
                language,
                phrase_a,
                "adversarial",
                "boundary",
                None,
                f"fronteira com {intent_b}",
            )
        )
        out.append(
            _record(
                intent_b,
                language,
                phrase_b,
                "adversarial",
                "boundary",
                None,
                f"fronteira com {intent_a}",
            )
        )
    return out


# ---------------------------------------------------------------------------
# Conjuntos adversariais curados.
# ---------------------------------------------------------------------------

FUSION_GROUPS: dict[str, dict[str, list[list[str]]]] = {
    "enter_rest_state": {
        "en": [
            ["rest a bit", "relax", "take a break", "unwind"],
            ["calm down", "settle down", "pause and rest"],
        ],
        "pt": [
            ["descanse um pouco", "relaxe", "tire um descanso", "repouse"],
            ["acalme-se", "pare e descanse", "descanse"],
        ],
    },
}

BOUNDARY_PAIRS: dict[str, list[tuple[str, str, str, str]]] = {
    "en": [
        ("abort", "stop", "maintain_state", "don't stop"),
        ("abort", "halt", "resume", "resume"),
        ("resume", "start again", "maintain_state", "keep going"),
        ("cancel", "cancel", "undo", "undo"),
        ("move_left", "left", "select", "select"),
        ("query_knowledge", "what is", "emotional_support", "i feel sad"),
    ],
    "pt": [
        ("abort", "pare", "maintain_state", "não pare"),
        ("abort", "interrompa", "resume", "retomar"),
        ("resume", "começar de novo", "maintain_state", "continue"),
        ("cancel", "cancelar", "undo", "desfazer"),
        ("move_left", "esquerda", "select", "selecione"),
        ("query_knowledge", "o que é", "emotional_support", "estou triste"),
    ],
}

# ---------------------------------------------------------------------------
# Montagem do dataset.
# ---------------------------------------------------------------------------


def assign_ids(records: list[Example]) -> list[Example]:
    for index, record in enumerate(records, start=1):
        record.id = f"ex_{index:06d}"
    return records


def build_dataset() -> list[Example]:
    all_records: list[Example] = []

    for intent in VALID_INTENTS:
        for language in LANGUAGES:
            seeds = SEEDS[intent][language]
            domain = INTENT_DOMAIN[intent]

            # Curados: seeds.
            group_name = f"{domain}.{intent}.{language}.01"
            for phrase in seeds:
                all_records.append(
                    _record(
                        intent,
                        language,
                        phrase,
                        "curated",
                        None,
                        group_name,
                        "seed curado",
                    )
                )

            # Template: até TARGET_PER_LANG (incluindo seeds já conta? não — template é adicional).
            # Meta: 60 por classe total. seeds ~6-8 + adversariais ~8 + template ~restante.
            template_target = max(0, TARGET_PER_LANG - len(seeds))
            variants = generate_template_variants(
                intent, language, seeds, template_target
            )
            all_records.extend(variants)

    # Adversariais de fusão.
    for intent, by_lang in FUSION_GROUPS.items():
        for language, groups in by_lang.items():
            all_records.extend(
                make_fusion_adversarials(intent, language, groups, start_seq=2)
            )

    # Adversariais de fronteira.
    for language, pairs in BOUNDARY_PAIRS.items():
        all_records.extend(make_boundary_pairs(language, pairs))

    # Nota monoverbal (regra de rótulo): registrada em notes de exemplos monoverbais
    # já presentes nos seeds ("left", "esquerda", ...). Nada a gerar extra.

    # Context-dependent: "start again" / "começar de novo" só significam
    # "resume" em sessão pausada; em speller significam "repeat". Marca o
    # contexto para desambiguar (Opção A).
    for record in all_records:
        if record.intent == "resume" and record.text.strip().lower() in {
            "start again",
            "começar de novo",
        }:
            record.context = "session_paused"

    assign_ids(all_records)
    return all_records


def validate_records(records: list[Example]) -> list[str]:
    errors: list[str] = []
    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    enum_intent = set(schema["properties"]["intent"]["enum"])
    enum_domain = set(schema["properties"]["domain"]["enum"])
    enum_lang = set(schema["properties"]["language"]["enum"])
    enum_source = set(schema["properties"]["source"]["enum"])
    enum_adv = set(schema["properties"]["adversarial_type"]["enum"])
    ids: set[str] = set()
    for index, rec in enumerate(records):
        if rec.id in ids:
            errors.append(f"dup id {rec.id}")
        ids.add(rec.id)
        if not rec.id or not rec.id.startswith("ex_"):
            errors.append(f"row {index}: bad id {rec.id}")
        if rec.domain not in enum_domain:
            errors.append(f"row {index}: bad domain {rec.domain}")
        if rec.intent not in enum_intent:
            errors.append(f"row {index}: bad intent {rec.intent}")
        if INTENT_DOMAIN.get(rec.intent) != rec.domain:
            errors.append(f"row {index}: intent/domain mismatch {rec.intent}/{rec.domain}")
        if rec.language not in enum_lang:
            errors.append(f"row {index}: bad language {rec.language}")
        if rec.source not in enum_source:
            errors.append(f"row {index}: bad source {rec.source}")
        if rec.adversarial_type not in enum_adv:
            errors.append(f"row {index}: bad adversarial_type {rec.adversarial_type}")
        if rec.source == "adversarial" and rec.adversarial_type is None:
            errors.append(f"row {index}: adversarial without type")
        if rec.source != "adversarial" and rec.adversarial_type is not None:
            errors.append(f"row {index}: non-adversarial with type")
        if rec.text.strip() == "":
            errors.append(f"row {index}: empty text")
        if rec.context.strip() == "":
            errors.append(f"row {index}: empty context")
        if rec.paraphrase_group is not None:
            expected_prefix = f"{rec.domain}.{rec.intent}.{rec.language}."
            if not rec.paraphrase_group.startswith(expected_prefix):
                errors.append(
                    f"row {index}: bad paraphrase_group {rec.paraphrase_group}"
                )
    return errors


def write_dataset(records: list[Example], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")


def print_stats(records: list[Example]) -> None:
    print(f"Total: {len(records)}")
    by_intent_lang = Counter((r.intent, r.language) for r in records)
    print("\nPor intent/idioma:")
    for intent in VALID_INTENTS:
        for language in LANGUAGES:
            print(f"  {intent:22s} {language}: {by_intent_lang[(intent, language)]}")
    print("\nPor source:")
    for source, count in sorted(Counter(r.source for r in records).items()):
        print(f"  {source}: {count}")
    print("\nPor adversarial_type:")
    for adv, count in sorted(Counter(r.adversarial_type for r in records).items(), key=lambda x: str(x[0])):
        print(f"  {adv}: {count}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Gera o dataset de intenções do NIOS.")
    parser.add_argument("--validate", action="store_true", help="valida o arquivo existente")
    parser.add_argument("--stats", action="store_true", help="imprime estatísticas")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH, help="arquivo de saída")
    args = parser.parse_args(argv)

    if args.validate:
        if not args.output.is_file():
            print(f"arquivo não encontrado: {args.output}")
            return 1
        records = [
            Example(**json.loads(line))
            for line in args.output.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        errors = validate_records(records)
        if errors:
            print(f"VALIDAÇÃO FALHOU ({len(errors)} erros):")
            for err in errors[:20]:
                print(f"  - {err}")
            return 1
        print(f"VALIDAÇÃO OK: {len(records)} registros em {args.output}")
        if args.stats:
            print_stats(records)
        return 0

    records = build_dataset()
    errors = validate_records(records)
    if errors:
        print(f"VALIDAÇÃO FALHOU ({len(errors)} erros):")
        for err in errors[:20]:
            print(f"  - {err}")
        return 1
    write_dataset(records, args.output)
    print(f"Dataset gerado: {args.output} ({len(records)} registros)")
    if args.stats:
        print_stats(records)
    return 0

if __name__ == "__main__":
    raise SystemExit(main())
