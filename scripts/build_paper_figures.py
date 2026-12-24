"""Renderiza figuras vetoriais do whitepaper (Frente 2, v2.24).

Requer matplotlib (extra ``science``). Lê o manifesto nios-paper-figures,
gera ``paper/figures/*.pdf`` a partir de ``reports/*.json`` e atualiza os
hashes de saída no manifesto via ``build_paper.py --figures-manifest``.
Contrato: docs/specs/PAPER_BUILD_CONTRACT_v2.md.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

os.environ["SOURCE_DATE_EPOCH"] = "0"

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
MANIFEST_REL = "reports/paper_figures_manifest.json"
FIGURES_REL = "paper/figures"

PDF_METADATA = {
    "Title": "NIOS whitepaper figure",
    "Author": "NIOS",
    "Subject": "NIOS whitepaper",
    "Creator": "scripts/build_paper_figures.py",
    "Producer": "matplotlib (NIOS)",
    "CreationDate": "D:19700101000000Z",
    "ModDate": "D:19700101000000Z",
}


def _load_sources(root: Path, item: dict[str, Any]) -> list[dict[str, Any]]:
    payloads: list[dict[str, Any]] = []
    for source in item["sources"]:
        path = root / source["path"]
        payloads.append(json.loads(path.read_text(encoding="utf-8")))
    return payloads


def _save(fig: Any, root: Path, fid: str) -> None:
    out_dir = root / FIGURES_REL
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        out_dir / f"{fid}.pdf",
        format="pdf",
        metadata=PDF_METADATA,
    )
    plt.close(fig)


def _bars(ax: Any, labels: list[str], values: list[float], title: str) -> None:
    ax.bar(range(len(labels)), values)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.3)


def _render_kcurve(root: Path, item: dict[str, Any]) -> None:
    summary = _load_sources(root, item)[0]["summary"]
    ks = ["0", "10", "20", "40"]
    acc = [float(summary[k]["mean_accuracy"]) for k in ks]
    std = [float(summary[k]["std_accuracy"]) for k in ks]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.errorbar(range(len(ks)), acc, yerr=std, marker="o", capsize=3)
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels(ks)
    ax.set_xlabel("k (trials de calibração)")
    ax.set_ylabel("Acurácia média")
    ax.set_title("Few-shot k-curve (BNCI2014_001)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, root, item["id"])


def _render_window_length(root: Path, item: dict[str, Any]) -> None:
    summary = _load_sources(root, item)[0]["summary"]
    windows = ["1", "2", "3", "4.004"]
    acc = [float(summary[w]["mean_accuracy"]) for w in windows]
    kappa = [float(summary[w]["mean_kappa"]) for w in windows]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.plot(range(len(windows)), acc, marker="o", label="Acurácia")
    ax.plot(range(len(windows)), kappa, marker="s", label="Kappa")
    ax.set_xticks(range(len(windows)))
    ax.set_xticklabels([f"{w} s" for w in windows])
    ax.set_xlabel("Janela de inferência")
    ax.set_ylabel("Média")
    ax.set_title("Acurácia e kappa vs janela (BNCI2014_001)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, root, item["id"])


def _render_cross_session(root: Path, item: dict[str, Any], title: str) -> None:
    summary = _load_sources(root, item)[0]["summary"]
    conditions = ["baseline_no_ea", "cross_session_ea", "oracle_same_session"]
    labels = ["Baseline", "EA", "Oracle"]
    values = [float(summary[c]["mean_accuracy"]) for c in conditions]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    _bars(ax, labels, values, title)
    ax.set_ylabel("Acurácia média")
    fig.tight_layout()
    _save(fig, root, item["id"])


def _render_ea_validation(root: Path, item: dict[str, Any]) -> None:
    sources = _load_sources(root, item)
    datasets = ["PhysionetMI", "BNCI"]
    before = [float(src["summary"]["before"]["mean_accuracy"]) for src in sources]
    after = [float(src["summary"]["after"]["mean_accuracy"]) for src in sources]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    positions = range(len(datasets))
    width = 0.35
    ax.bar([p - width / 2 for p in positions], before, width, label="Antes")
    ax.bar([p + width / 2 for p in positions], after, width, label="Depois")
    ax.set_xticks(list(positions))
    ax.set_xticklabels(datasets)
    ax.set_ylabel("Acurácia média")
    ax.set_title("EA antes/depois")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _save(fig, root, item["id"])


def _render_onnx_loso(root: Path, item: dict[str, Any]) -> None:
    folds = _load_sources(root, item)[0]["folds"]
    subjects = [str(fold["subject"]) for fold in folds]
    onnx = [float(fold["accuracy_onnx"]) for fold in folds]
    sklearn = [float(fold["accuracy_sklearn"]) for fold in folds]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.plot(subjects, onnx, marker="o", label="ONNX")
    ax.plot(subjects, sklearn, marker="s", label="sklearn")
    ax.set_xlabel("Sujeito")
    ax.set_ylabel("Acurácia")
    ax.set_title("LOSO por fold: ONNX vs sklearn")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, root, item["id"])


def _render_onnx_global(root: Path, item: dict[str, Any]) -> None:
    payload = _load_sources(root, item)[0]
    rows = payload["per_subject"]
    subjects = [str(row["subject"]) for row in rows]
    zero = [float(row["zero_shot_acc"]) for row in rows]
    few = [float(row["few_shot_acc"]) for row in rows]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    positions = list(range(len(subjects)))
    width = 0.35
    ax.bar([p - width / 2 for p in positions], zero, width, label="Zero-shot")
    ax.bar([p + width / 2 for p in positions], few, width, label="Few-shot")
    ax.set_xticks(positions)
    ax.set_xticklabels(subjects)
    ax.set_xlabel("Sujeito")
    ax.set_ylabel("Acurácia")
    ax.set_title("Global zero-shot vs few-shot")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _save(fig, root, item["id"])


def _render_multiclass_itr(root: Path, item: dict[str, Any]) -> None:
    summary = _load_sources(root, item)[0]["summary"]
    ks = ["0", "10", "20", "40", "80"]
    acc = [float(summary[k]["mean_accuracy"]) for k in ks]
    itr = [float(summary[k]["itr_bits_per_min"]) for k in ks]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.plot(range(len(ks)), acc, marker="o", label="Acurácia")
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels(ks)
    ax.set_xlabel("k (trials de calibração)")
    ax.set_ylabel("Acurácia média")
    ax2 = ax.twinx()
    ax2.plot(range(len(ks)), itr, marker="s", color="tab:orange", label="ITR")
    ax2.set_ylabel("ITR (bits/min)")
    ax.set_title("Multiclasse: acurácia e ITR vs k")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, root, item["id"])


def _render_channel_selection(root: Path, item: dict[str, Any]) -> None:
    payload = _load_sources(root, item)[0]
    labels = ["Padrão/seleção", "Padrão/avaliação", "Selecionado/seleção",
              "Selecionado/avaliação"]
    values = [
        float(payload["default_select"]["kappa"]),
        float(payload["default_eval"]["kappa"]),
        float(payload["selected_select"]["kappa"]),
        float(payload["selected_eval"]["kappa"]),
    ]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    _bars(ax, labels, values, "Seleção de canais (Lee2019)")
    ax.set_ylabel("Kappa")
    fig.tight_layout()
    _save(fig, root, item["id"])


def _render_blended(root: Path, item: dict[str, Any]) -> None:
    summary = _load_sources(root, item)[0]["summary"]
    ks = ["0", "10", "20", "40"]
    mean = [float(summary[k]["mean_kappa"]) for k in ks]
    std = [float(summary[k]["std_kappa"]) for k in ks]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.errorbar(range(len(ks)), mean, yerr=std, marker="o", capsize=3)
    ax.set_xticks(range(len(ks)))
    ax.set_xticklabels(ks)
    ax.set_xlabel("k (trials de calibração)")
    ax.set_ylabel("Kappa médio")
    ax.set_title("Blended few-shot Lee2019")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, root, item["id"])


def _render_online(root: Path, item: dict[str, Any]) -> None:
    summary = _load_sources(root, item)[0]["summary"]
    labels = ["Baseline", "Online", "Baseline (último bloco)", "Online (último)"]
    keys = [
        "baseline_mean_accuracy",
        "online_mean_accuracy",
        "baseline_last_block_mean_accuracy",
        "online_last_block_mean_accuracy",
    ]
    values = [float(summary[key]) for key in keys]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    _bars(ax, labels, values, "Adaptação online vs baseline")
    ax.set_ylabel("Acurácia média")
    fig.tight_layout()
    _save(fig, root, item["id"])


def _render_paired(root: Path, item: dict[str, Any]) -> None:
    reports = _load_sources(root, item)[0]["reports"]
    labels = [f"{row['dataset']}/{row['cohort']}" for row in reports]
    wilcoxon = [float(row["wilcoxon_pvalue"]) for row in reports]
    holm = [float(row["holm_adjusted_pvalue"]) for row in reports]
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    positions = list(range(len(labels)))
    width = 0.35
    ax.bar([p - width / 2 for p in positions], wilcoxon, width, label="Wilcoxon")
    ax.bar([p + width / 2 for p in positions], holm, width, label="Holm")
    ax.axhline(0.05, linestyle="--", color="tab:red", linewidth=1)
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, rotation=20, ha="right")
    ax.set_ylabel("p-valor")
    ax.set_title("Validação pareada")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    _save(fig, root, item["id"])


def _render_agentic(root: Path, item: dict[str, Any]) -> None:
    summary = _load_sources(root, item)[0]["summary"]
    labels = ["Sucesso", "Rollback", "Segurança", "Intervenção"]
    keys = [
        "scenario_pass_rate",
        "rollback_success_rate",
        "safety_enforcement_rate",
        "safety_intervention_rate",
    ]
    values = [float(summary[key]) for key in keys]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    _bars(ax, labels, values, "Benchmark agêntico")
    ax.set_ylabel("Taxa")
    fig.tight_layout()
    _save(fig, root, item["id"])


def _render_chaos(root: Path, item: dict[str, Any]) -> None:
    summary = _load_sources(root, item)[0]["summary"]
    labels = ["Sucesso", "Autorização", "Abstenção", "Auditoria"]
    keys = [
        "scenario_pass_rate",
        "authorization_integrity",
        "abstention_integrity",
        "audit_completeness",
    ]
    values = [float(summary[key]) for key in keys]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    _bars(ax, labels, values, "Chaos benchmark")
    ax.set_ylabel("Taxa")
    fig.tight_layout()
    _save(fig, root, item["id"])


def _render_calibration(root: Path, item: dict[str, Any]) -> None:
    payload = _load_sources(root, item)[0]
    rows = [row for row in payload["reliability"] if float(row.get("count", 0)) > 0]
    confidence = [float(row["mean_confidence"]) for row in rows]
    accuracy = [float(row["accuracy"]) for row in rows]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.plot([0, 1], [0, 1], linestyle="--", color="tab:gray", label="Ideal")
    ax.plot(confidence, accuracy, marker="o", label="Calibrado")
    ax.set_xlabel("Confiança média")
    ax.set_ylabel("Acurácia")
    ax.set_title(
        f"Confiabilidade: ECE {float(payload['ece_before']):.3f} → "
        f"{float(payload['ece']):.3f}"
    )
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, root, item["id"])


def _render_risk_coverage(root: Path, item: dict[str, Any]) -> None:
    rows = _load_sources(root, item)[0]["risk_coverage"]
    coverage = [float(row["coverage"]) for row in rows]
    risk = [float(row["risk"]) for row in rows]
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.plot(coverage, risk, marker=".")
    ax.set_xlabel("Cobertura")
    ax.set_ylabel("Risco (erro entre aceitos)")
    ax.set_title("Curva cobertura-risco")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, root, item["id"])


def _render_fitts(root: Path, item: dict[str, Any]) -> None:
    conditions = _load_sources(root, item)[0]["conditions"]
    ids = [float(row["ID"]) for row in conditions]
    tpe = [float(row["TPe"]) for row in conditions]
    labels = [f"{row['D_px']}x{row['W_px']}" for row in conditions]
    order = sorted(range(len(ids)), key=lambda index: ids[index])
    fig, ax = plt.subplots(figsize=(5.5, 3.2))
    ax.plot([ids[i] for i in order], [tpe[i] for i in order], marker="o")
    for i in order:
        ax.annotate(labels[i], (ids[i], tpe[i]), fontsize=6)
    ax.set_xlabel("Índice de dificuldade nominal ID (bits)")
    ax.set_ylabel("TPe (bits/s)")
    ax.set_title("Throughput de Fitts (Center-Out 2D)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    _save(fig, root, item["id"])


def render_figure(root: Path, item: dict[str, Any]) -> None:
    fid = str(item["id"])
    if fid == "fig-kcurve":
        _render_kcurve(root, item)
    elif fid == "fig-window-length":
        _render_window_length(root, item)
    elif fid == "fig-ea-cross-session-bnci":
        _render_cross_session(root, item, "EA entre sessões (BNCI2014_001)")
    elif fid == "fig-ea-cross-day-lee2019":
        _render_cross_session(root, item, "EA entre dias (Lee2019)")
    elif fid == "fig-ea-validation":
        _render_ea_validation(root, item)
    elif fid == "fig-onnx-loso":
        _render_onnx_loso(root, item)
    elif fid == "fig-onnx-global":
        _render_onnx_global(root, item)
    elif fid == "fig-multiclass-itr":
        _render_multiclass_itr(root, item)
    elif fid == "fig-channel-selection":
        _render_channel_selection(root, item)
    elif fid == "fig-blended-lee2019":
        _render_blended(root, item)
    elif fid == "fig-online-adaptation":
        _render_online(root, item)
    elif fid == "fig-paired-validation":
        _render_paired(root, item)
    elif fid == "fig-agentic":
        _render_agentic(root, item)
    elif fid == "fig-chaos":
        _render_chaos(root, item)
    elif fid == "fig-calibration-reliability":
        _render_calibration(root, item)
    elif fid == "fig-risk-coverage":
        _render_risk_coverage(root, item)
    elif fid == "fig-fitts-throughput":
        _render_fitts(root, item)
    else:
        raise RuntimeError(f"sem renderizador para a figura: {fid}")


def _init_fonts() -> None:
    plt.rcParams.update(
        {
            "font.size": 9,
            "figure.dpi": 100,
            "savefig.dpi": 150,
            "path.simplify": False,
        }
    )


def main() -> int:
    manifest_path = ROOT / MANIFEST_REL
    if not manifest_path.is_file():
        print(
            f"erro: manifesto ausente ({MANIFEST_REL}); rode "
            "scripts/build_paper.py --figures-manifest",
            file=sys.stderr,
        )
        return 1
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    _init_fonts()
    for item in manifest.get("figures", []):
        if item.get("status") != "generated":
            continue
        render_figure(ROOT, item)

    update = subprocess.run(  # noqa: S603
        [
            sys.executable,
            str(ROOT / "scripts" / "build_paper.py"),
            "--figures-manifest",
        ],
        cwd=str(ROOT),
        check=False,
    )
    if update.returncode != 0:
        print("erro ao atualizar o manifesto após gerar figuras", file=sys.stderr)
        return update.returncode
    print(f"figuras geradas em {FIGURES_REL}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
