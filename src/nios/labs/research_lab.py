"""Neural Research Lab: EEG real, benchmark e inferência no dashboard.

Nove abas:

1. **Visualização de EEG** — epochs reais do PhysionetMI via MOABB/MNE, sinal
   bruto, densidade espectral e topomapa de potência alfa.
2. **Benchmark & Validação** — lê os relatórios JSON versionados em
   ``reports/`` (acurácia, IC, p-valor, folds por sujeito) e o relatório do
   artefato ONNX.
3. **Inferência ao Vivo** — sintetiza uma janela de imagética motora e roda o
   artefato ONNX real, amostra a amostra, pela ``NeuralAPI``.
4. **Loop Fechado** — decodificação contínua, arena Center-Out 2D e
   neurofeedback.
5. **Ecossistema** — inspeção e execução dos Neural Apps oficiais.
6. **Tri-Modal** — SSVEP via CCA, P300 via xDAWN e fusão híbrida.
7. **Cofre & Flight Recorder** — criptografia autenticada, replay
   determinístico e auditoria encadeada por hash.
8. **CLI & Bridge Externa** — diagnóstico `nios doctor`, comandos da CLI e
   simulação de envio/recebimento na bridge HTTP local.
9. **Alcance & Interop** — catálogo de headsets, harmonização de sinal
   (notch/reamostragem/qualidade), export EEG-BIDS e SDKs TypeScript/C#/Python.

Tudo roda localmente; os experimentos sintéticos usam geradores semeados.
"""

from __future__ import annotations

import importlib.util
import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
import streamlit as st
from numpy.typing import NDArray

from nios.data.motor_imagery import MOTOR_CHANNELS, WINDOW_SECONDS
from nios.neural_api import NeuralAPI, NeuralAPIConfig
from nios.types import ConsentLevel, NeuralSignal

ROOT = Path(__file__).resolve().parents[3]
REPORTS_DIR = ROOT / "reports"
DEFAULT_MODEL = ROOT / "models" / "motor_imagery_v1.onnx"
BENCHMARK_GLOB = "benchmark_*.json"
MODEL_REPORT = "model_motor_imagery_v1.json"

STREAM_RATE = 250
LEFT_HAND = "left_hand"
RIGHT_HAND = "right_hand"
ALPHA_BAND = (8.0, 13.0)
PREVIEW_SECONDS = 5.0
CONFIDENCE_WINDOW = 2
WINDOW_MARGIN_SAMPLES = 8
CONFIDENCE_FLOOR = 0.5
ARTIFACT_FRAME_INDEX = 5
VAULT_DEMO_ITERATIONS = 10_000

FloatArray = NDArray[np.float64]
LabelArray = NDArray[np.str_]


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, dict) else None


def load_benchmark_reports() -> list[dict[str, Any]]:
    """Read every per-decoder benchmark report, skipping the summaries."""
    reports: list[dict[str, Any]] = []
    for path in sorted(REPORTS_DIR.glob(BENCHMARK_GLOB)):
        payload = _read_json(path)
        if payload is None or "mean_accuracy" not in payload:
            continue
        dataset = payload.get("dataset") or {}
        reports.append(
            {
                "file": path.name,
                "protocol": payload.get("protocol", "?"),
                "decoder": payload.get("decoder", "?"),
                "alignment": payload.get("alignment", "none"),
                "accuracy": float(payload.get("mean_accuracy", 0.0)),
                "ci_low": payload.get("ci_low"),
                "ci_high": payload.get("ci_high"),
                "p_value": payload.get("p_value"),
                "subjects": len(dataset.get("subjects", [])),
                "channels": len(dataset.get("channels", [])),
                "leakage_free": payload.get("leakage_free"),
                "per_group": payload.get("per_group_accuracy", {}),
                "folds": payload.get("folds", []),
                "trials": payload.get("num_trials"),
            }
        )
    return reports


def _format_accuracy(value: float) -> str:
    return f"{value:.3f}"


def render_benchmark_tab() -> None:
    """Benchmark results straight from the versioned JSON reports."""
    st.subheader("Relatórios de benchmark (cross/within-sujeito)")
    reports = load_benchmark_reports()
    if not reports:
        st.warning(
            f"Nenhum relatório em `{REPORTS_DIR}`. Rode `scripts/benchmark_moabb.py` primeiro."
        )
        return

    import pandas as pd  # noqa: PLC0415 - só o dashboard precisa de pandas

    frame = pd.DataFrame(
        [
            {
                "Arquivo": item["file"],
                "Protocolo": item["protocol"],
                "Decoder": item["decoder"],
                "Alinhamento": item["alignment"],
                "Canais": item["channels"],
                "Sujeitos": item["subjects"],
                "Acurácia": _format_accuracy(item["accuracy"]),
                "IC 95%": (
                    f"[{item['ci_low']:.3f}; {item['ci_high']:.3f}]"
                    if item["ci_low"] is not None
                    else "—"
                ),
                "p-valor": (
                    f"{item['p_value']:.4f}" if item["p_value"] is not None else "—"
                ),
            }
            for item in reports
        ]
    )
    st.dataframe(frame, use_container_width=True, hide_index=True)

    labels = [f"{item['file']}" for item in reports]
    selected = st.selectbox("Detalhar relatório", labels, key="lab_report")
    item = reports[labels.index(selected)]

    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Acurácia", _format_accuracy(item["accuracy"]), "acaso = 0,500")
    if item["ci_low"] is not None:
        col_b.metric("IC 95% inferior", f"{item['ci_low']:.3f}")
    if item["p_value"] is not None:
        col_c.metric("p-valor", f"{item['p_value']:.4f}")
    col_d.metric("Trials", item["trials"] or "—")

    if item["per_group"]:
        st.caption("Acurácia por sujeito (grupo de teste)")
        series = pd.Series(item["per_group"], name="acuracia")
        st.bar_chart(series, height=280)

    leakage = "sim" if item["leakage_free"] else "não verificado"
    st.caption(f"Leakage-free: {leakage} · decoder `{item['decoder']}` em "
               f"{item['protocol']} com alinhamento `{item['alignment']}`.")

    with st.expander("BNCI2014_001 — Few-Shot (v2.1)", expanded=False):
        st.markdown(
            "| decodificador | modo | k | acurácia |\n"
            "|---|---|---|---|\n"
            "| CSP | zero-shot | 0 | 0,612 |\n"
            "| Filter Bank CSP | zero-shot | 0 | 0,637 |\n"
            "| Riemann (tangente) | zero-shot | 0 | 0,640 |\n"
            "| CSP | subject_specific | 10 / 40 | 0,596 / 0,641 |\n"
            "| Filter Bank CSP | threshold | 10 / 40 | 0,627 / 0,645 |\n"
            "| Riemann MDM (blending) | riemann_mdm | 10 / 40 | 0,623 / 0,722 |\n"
        )
        st.caption(
            "Riemann MDM cruza 70% com k=40 trials (20/classe). "
            "Com k=10 (5/classe) não supera o zero-shot."
        )

    model_report = _read_json(REPORTS_DIR / MODEL_REPORT)
    if model_report:
        st.divider()
        st.subheader("Artefato ONNX versionado")
        left, right = st.columns(2)
        left.metric(
            "LOSO do modelo",
            _format_accuracy(float(model_report["cross_subject_accuracy"])),
        )
        right.metric("p-valor (permutação)", f"{float(model_report['p_value']):.4f}")
        st.json(
            {
                "modelo": model_report["model"],
                "canais": model_report["channels"],
                "sujeitos": model_report["subjects"],
                "epochs": model_report["epochs"],
                "janela_s": model_report["window_seconds"],
                "features": model_report["n_features"],
                "paridade_onnx_sklearn": model_report["onnx_sklearn_agreement"],
            }
        )
    else:
        st.info(
            "Artefato não encontrado. Gere com `python scripts/train_motor_imagery_onnx.py`."
        )


@st.cache_data(show_spinner="Carregando epochs reais do MOABB...")
def _load_subject_epochs(
    subject: int, channels: tuple[str, ...]
) -> tuple[FloatArray, LabelArray, float]:
    """Load one PhysionetMI subject as ``(epochs, labels, sfreq)``."""
    from nios.data.neural_dataset_provider import NeuralDatasetProvider  # noqa: PLC0415

    record = NeuralDatasetProvider().load_moabb(
        subject_id=subject, channels=list(channels)
    )
    data = np.asarray(record.data, dtype=float)
    by_channel = data.reshape(
        record.num_channels, record.num_epochs, record.epoch_samples
    )
    epochs: FloatArray = np.asarray(np.transpose(by_channel, (1, 0, 2)), dtype=float)
    return epochs, np.asarray(record.epoch_labels, dtype=str), float(record.sampling_rate)


def render_eeg_tab() -> None:
    """Real EEG epochs: raw signal, spectrum and an alpha-band topomap."""
    st.subheader("EEG real do PhysionetMI (MOABB)")
    if importlib.util.find_spec("mne") is None:
        st.error(
            "Instale o extra científico para visualizar EEG real: "
            "`pip install -e \".[science]\"`."
        )
        return

    col_a, col_b = st.columns([1, 2])
    subject = col_a.number_input("Sujeito", min_value=1, max_value=20, value=1, step=1)
    default_channels = ["C3", "Cz", "C4", "FC3", "FC4", "CP3", "CP4"]
    channels = col_b.multiselect(
        "Canais",
        options=[*MOTOR_CHANNELS, "FCz", "CP1", "CP2", "CP4", "C1", "C2"],
        default=default_channels,
    )
    if not channels:
        st.info("Escolha ao menos um canal.")
        return

    try:
        epochs, labels, sfreq = _load_subject_epochs(int(subject), tuple(channels))
    except Exception as error:  # falha visível, não silenciosa
        st.error(f"Falha ao carregar o sujeito {subject}: {error}")
        return

    st.caption(
        f"{epochs.shape[0]} epochs · {epochs.shape[1]} canais · {sfreq:.0f} Hz · "
        f"{epochs.shape[2] / sfreq:.2f} s por epoch · rótulos "
        f"{sorted(set(labels.tolist()))}"
    )

    import pandas as pd  # noqa: PLC0415

    first_epoch = epochs[0]
    preview = min(int(PREVIEW_SECONDS * sfreq), first_epoch.shape[1])
    time_axis = np.arange(preview) / sfreq
    raw = pd.DataFrame(
        first_epoch[:, :preview].T, index=time_axis, columns=list(channels)
    )
    st.caption("Sinal bruto (primeiro epoch)")
    st.line_chart(raw, height=260)

    from scipy.signal import welch  # noqa: PLC0415

    freqs, spectrum = welch(epochs[0], fs=sfreq, nperseg=min(256, first_epoch.shape[1]))
    psd = pd.DataFrame({"Hz": freqs, **{
        channel: spectrum[index] for index, channel in enumerate(channels)
    }}).set_index("Hz")
    st.caption("Densidade espectral de potência (Welch)")
    st.line_chart(psd, height=260)

    try:
        import matplotlib.pyplot as plt  # noqa: PLC0415
        import mne  # noqa: PLC0415

        low, high = ALPHA_BAND
        mask = (freqs >= low) & (freqs < high)
        alpha_power = np.log10(spectrum[:, mask].mean(axis=1) + 1e-12)
        info = mne.create_info(list(channels), sfreq=sfreq, ch_types="eeg")
        montage = mne.channels.make_standard_montage("colin27_1020")
        info.set_montage(montage, match_case=False, on_missing="ignore")
        figure, axis = plt.subplots(figsize=(5, 4))
        mne.viz.plot_topomap(alpha_power, info, axes=axis, show=False, contours=4)
        axis.set_title(f"Potência alfa {low:.0f}-{high:.0f} Hz")
        st.pyplot(figure, use_container_width=False)
        plt.close(figure)
    except Exception as error:  # topomapa é complementar
        st.info(f"Topomapa indisponível para esta montagem: {error}")


def _synthetic_window(
    intent: str, mu_amplitude: float, noise: float, seed: int = 42
) -> FloatArray:
    """Synthesize a ``(channels, samples)`` motor-imagery window.

    Left-hand imagery desynchronizes the left hemisphere (C3/C1/FC3), so the
    mu amplitude is *lower* there for ``left_hand`` and lower on the right
    hemisphere for ``right_hand``.
    """
    rng = np.random.default_rng(seed)
    samples = int(np.ceil(WINDOW_SECONDS * STREAM_RATE)) + WINDOW_MARGIN_SAMPLES
    time_axis = np.arange(samples) / STREAM_RATE
    window = rng.normal(scale=noise, size=(len(MOTOR_CHANNELS), samples))
    mu = np.sin(2 * np.pi * 10.0 * time_axis)
    left = slice(0, 3)  # FC3, C3, C1
    right = slice(5, 8)  # C4, FC4, CP3 (aproximação de hemisfério direito)
    window[left] += mu_amplitude * mu
    window[right] += mu_amplitude * mu
    if intent == LEFT_HAND:
        window[left] *= 0.35
    else:
        window[right] *= 0.35
    return window


def _stream_window(window: FloatArray) -> tuple[str, float, list[float], str]:
    """Feed a window sample by sample through the real ONNX-backed API."""
    api = NeuralAPI(NeuralAPIConfig(onnx_model_path=str(DEFAULT_MODEL)))
    return _stream_window_with_api(window, api)


def _stream_window_with_api(
    window: FloatArray, api: NeuralAPI
) -> tuple[str, float, list[float], str]:
    """Feed a window sample by sample through the given API."""
    confidences: list[float] = []
    intent = "idle_observe"
    confidence = 0.0
    for index in range(window.shape[1]):
        signal = NeuralSignal(
            channels=window[:, index].tolist(),
            sample_rate=STREAM_RATE,
            source="synthetic_motor_imagery",
        )
        packet = api.decode(signal, ConsentLevel.READ_ONLY)
        intent = packet.intent
        confidence = packet.confidence
        confidences.append(confidence)
    return intent, confidence, confidences, api.backend


def render_inference_tab() -> None:
    """Run the versioned ONNX artifact on a synthesized imagery window."""
    st.subheader("Inferência ao vivo (artefato ONNX)")
    if not DEFAULT_MODEL.exists():
        st.error(
            f"Artefato ausente: `{DEFAULT_MODEL}`. Gere com "
            "`python scripts/train_motor_imagery_onnx.py`."
        )
        return

    col_a, col_b, col_c = st.columns(3)
    intent = col_a.selectbox("Intenção simulada", [LEFT_HAND, RIGHT_HAND], key="lab_intent")
    mu_amplitude = col_b.slider("Amplitude mu (µV)", 0.0, 5.0, 1.5, 0.1, key="lab_mu")
    noise = col_c.slider("Ruído (µV)", 0.0, 2.0, 0.5, 0.1, key="lab_noise")

    calib_k = st.selectbox(
        "Calibração few-shot (v2.1)",
        [0, 10, 40],
        key="lab_calib_k",
        help="k=0 zero-shot; k=10/40 ajusta o MDM riemanniano com k trials.",
    )

    if st.button("▶️ Rodar inferência", type="primary", key="lab_run"):
        window = _synthetic_window(intent, mu_amplitude, noise)
        api = NeuralAPI(NeuralAPIConfig(onnx_model_path=str(DEFAULT_MODEL)))
        if calib_k and calib_k > 0:
            _progress = getattr(st, "progress", None)
            _bar = _progress(0) if _progress is not None else None
            trials_list: list[FloatArray] = []
            for i in range(calib_k):
                trials_list.append(
                    _synthetic_window(intent, mu_amplitude, noise, seed=42 + i)
                )
                if _bar is not None:
                    _bar.progress((i + 1) / calib_k)
            trials = np.stack(trials_list)
            labels = np.asarray([intent] * calib_k)
            result_calib = api.calibrate_trials(trials, labels)
            st.session_state["lab_calib_status"] = result_calib.message
            if _bar is not None:
                try:
                    _bar.empty()
                except Exception:  # noqa: S110
                    pass
        decoded, confidence, history, backend = _stream_window_with_api(window, api)
        st.session_state["lab_result"] = {
            "simulated": intent,
            "decoded": decoded,
            "confidence": confidence,
            "backend": backend,
            "history": history[-CONFIDENCE_WINDOW * STREAM_RATE :],
            "channels": len(window),
            "window_seconds": window.shape[1] / STREAM_RATE,
            "calib_k": calib_k,
        }

    result = st.session_state.get("lab_result")
    if result is None:
        st.info("Ajuste os parâmetros e rode a inferência.")
        return

    import pandas as pd  # noqa: PLC0415

    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Intenção simulada", result["simulated"])
    col_b.metric("Decodificada", result["decoded"])
    col_c.metric("Confiança", f"{result['confidence']:.3f}")

    st.caption(
        f"Backend `{result['backend']}` · {result['channels']} canais · "
        f"janela {result['window_seconds']:.2f} s · calib k={result.get('calib_k', 0)} · "
        f"acerto: {'sim' if result['decoded'] == result['simulated'] else 'não'}"
    )
    calib_status = st.session_state.get("lab_calib_status")
    if calib_status:
        st.caption(f"Calibração: {calib_status}")
    history = pd.Series(result["history"], name="confiança")
    st.line_chart(history, height=220)

    with st.expander("Contrato do artefato"):
        st.code(
            json.dumps(
                {
                    "model": DEFAULT_MODEL.name,
                    "channels": list(MOTOR_CHANNELS),
                    "window_seconds": WINDOW_SECONDS,
                    "sampling_rate": STREAM_RATE,
                },
                indent=2,
            ),
            language="json",
        )


def _arena_svg(
    status: dict[str, Any], *, arena: float = 1.0, target_radius: float = 0.25, size: int = 400
) -> str:
    """Render the Center-Out 2D arena as inline SVG from ``task.status()``."""
    import html as _html  # noqa: PLC0415

    pad = 64.0
    centre = size / 2.0
    scale = (size - 2.0 * pad) / (2.0 * arena)

    def _px(point: Any) -> tuple[float, float]:
        x = float(point[0])
        y = float(point[1])
        return pad + (x + arena) * scale, pad + (arena - y) * scale

    cursor = status.get("cursor", (0.0, 0.0))
    target = status.get("target", (0.0, 0.0))
    target_label = str(status.get("target_label") or "—")
    trail = list(status.get("trail") or [(0.0, 0.0)])
    hit = bool(status.get("hit"))
    frozen = bool(status.get("frozen"))
    timed_out = bool(status.get("timed_out"))
    state = "HIT" if hit else "TIMEOUT" if timed_out else "FROZEN" if frozen else ""
    target_color = "#22c55e" if hit else "#ef4444" if timed_out else "#f97316"
    cursor_color = "#94a3b8" if frozen else "#38bdf8"
    radius = max(float(target_radius) * scale, 6.0)
    tx, ty = _px(target)
    cx, cy = _px(cursor)
    points = " ".join(f"{px:.1f},{py:.1f}" for px, py in (_px(point) for point in trail))
    state_svg = (
        f'<text x="{size - 16}" y="24" text-anchor="end" fill="{cursor_color}" '
        f'font-family="monospace" font-size="14" font-weight="700">{state}</text>'
        if state
        else ""
    )
    edge = size - pad
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" '
        f'viewBox="0 0 {size} {size}" role="img" '
        f'aria-label="Arena Center-Out 2D: cursor ({float(cursor[0]):+.2f}, '
        f'{float(cursor[1]):+.2f}), alvo {_html.escape(target_label)}">'
        f'<rect x="1" y="1" width="{size - 2}" height="{size - 2}" rx="14" '
        'fill="#0b0f17" stroke="#30363d" stroke-width="2"/>'
        f'<circle cx="{centre:.1f}" cy="{centre:.1f}" r="{scale:.1f}" fill="none" '
        'stroke="#1f2633" stroke-width="1" stroke-dasharray="4 6"/>'
        f'<circle cx="{centre:.1f}" cy="{centre:.1f}" r="{scale / 2:.1f}" fill="none" '
        'stroke="#1f2633" stroke-width="1" stroke-dasharray="4 6"/>'
        f'<line x1="{pad:.1f}" y1="{centre:.1f}" x2="{edge:.1f}" y2="{centre:.1f}" '
        'stroke="#1f2633" stroke-width="1"/>'
        f'<line x1="{centre:.1f}" y1="{pad:.1f}" x2="{centre:.1f}" y2="{edge:.1f}" '
        'stroke="#1f2633" stroke-width="1"/>'
        f'<text x="18" y="24" fill="#8b949e" font-family="monospace" font-size="13">'
        f'CURSOR ({float(cursor[0]):+.2f}, {float(cursor[1]):+.2f}) · ALVO '
        f'{_html.escape(target_label)}</text>'
        f'{state_svg}'
        f'<text x="{pad / 2:.1f}" y="{centre + 4:.1f}" fill="#8b949e" '
        'font-family="monospace" font-size="12">L</text>'
        f'<text x="{edge + 8:.1f}" y="{centre + 4:.1f}" fill="#8b949e" '
        'font-family="monospace" font-size="12">R</text>'
        f'<text x="{centre:.1f}" y="{pad - 14:.1f}" text-anchor="middle" fill="#8b949e" '
        'font-family="monospace" font-size="12">FEET</text>'
        f'<text x="{centre:.1f}" y="{edge + 22:.1f}" text-anchor="middle" fill="#8b949e" '
        'font-family="monospace" font-size="12">TONGUE</text>'
        f'<polyline points="{points}" fill="none" stroke="#38bdf8" stroke-opacity="0.55" '
        'stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>'
        f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="{radius:.1f}" fill="{target_color}" '
        f'fill-opacity="0.16" stroke="{target_color}" stroke-width="2.5"/>'
        f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="4" fill="{target_color}"/>'
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="9" fill="{cursor_color}" '
        'stroke="#e6edf3" stroke-width="2"/>'
        "</svg>"
    )


def render_realtime_tab() -> None:  # noqa: PLR0912, PLR0915
    """Closed-loop real-time decoder + Center-Out neurofeedback (v2.3)."""
    st.subheader("Loop fechado (tempo real)")
    st.caption(
        "Decodificação contínua com buffer circular, janelas deslizantes, "
        "suavização temporal, período refratário e tarefa Center-Out 2D."
    )
    # Continuous decoder controls
    col_a, col_b, col_c = st.columns(3)
    window_size = int(
        col_a.number_input("Janela (amostras)", min_value=32, max_value=1024, value=256, step=32)
    )
    update_ms = int(col_b.slider("Atualização (ms)", 25, 250, 100, 25))
    smoothing = int(col_c.slider("Suavização (janelas)", 1, 10, 5))
    col_d, col_e = st.columns(2)
    refractory_ms = int(col_d.slider("Refratário (ms)", 50, 500, 200, 50))
    n_samples = int(
        col_e.number_input("Amostras", min_value=64, max_value=2000, value=512, step=64)
    )
    abstention = float(
        st.slider("Limiar de abstenção", 0.0, 1.0, 0.0, 0.05, key="lab_rt_abstention")
    )

    # Calibração few-shot (10-20 trials) antes do loop fechado.
    st.divider()
    st.subheader("Calibração few-shot (Center-Out)")
    _calib_k = int(
        st.slider("Trials de calibração", 10, 20, 10, 1, key="lab_rt_calib_k")
    )
    if st.button("🎯 Calibrar few-shot", key="lab_rt_calib_run"):
        if DEFAULT_MODEL.exists():
            _api = NeuralAPI(NeuralAPIConfig(onnx_model_path=str(DEFAULT_MODEL)))
        else:
            _api = NeuralAPI()
        _progress = getattr(st, "progress", None)
        _bar = _progress(0) if _progress is not None else None
        _trials: list[FloatArray] = []
        _half = _calib_k // 2
        for i in range(_half):
            _trials.append(_synthetic_window("left_hand", 1.5, 0.5, seed=100 + i))
            if _bar is not None:
                _bar.progress((i + 1) / _calib_k)
        for i in range(_calib_k - _half):
            _trials.append(_synthetic_window("right_hand", 1.5, 0.5, seed=200 + i))
            if _bar is not None:
                _bar.progress((_half + i + 1) / _calib_k)
        _labels = np.asarray(["left_hand"] * _half + ["right_hand"] * (_calib_k - _half))
        _res = _api.calibrate_trials(np.stack(_trials), _labels)
        st.session_state["lab_rt_calibrated_api"] = _api
        st.session_state["lab_rt_calib_status"] = _res.message
        if _bar is not None:
            try:
                _bar.empty()
            except Exception:  # noqa: S110
                pass
    _calib_status = st.session_state.get("lab_rt_calib_status")
    if _calib_status:
        st.caption(f"Calibração: {_calib_status}")

    if st.button(
        "▶️ Rodar loop fechado", type="primary", key="lab_realtime_run"
    ):
        from nios.continuous_decoder import ContinuousDecoder  # noqa: PLC0415

        if "lab_rt_calibrated_api" in st.session_state:
            api = st.session_state["lab_rt_calibrated_api"]
        elif DEFAULT_MODEL.exists():
            api = NeuralAPI(NeuralAPIConfig(onnx_model_path=str(DEFAULT_MODEL)))
        else:
            api = NeuralAPI()
        api.config.abstention_threshold = abstention
        decoder = ContinuousDecoder(
            api=api,
            window_size=window_size,
            update_interval_ms=update_ms,
            smoothing_window=smoothing,
            refractory_ms=refractory_ms,
            sample_rate=STREAM_RATE,
        )
        window = _synthetic_window("left_hand", mu_amplitude=1.5, noise=0.5)
        for index in range(min(n_samples, window.shape[1])):
            channels = window[:, index % window.shape[1]].tolist()
            sig = NeuralSignal(channels=channels, sample_rate=STREAM_RATE, source="realtime")
            decoder.push(sig)
        st.session_state["lab_realtime_result"] = {
            "samples": decoder.buffer_size,
            "prediction": decoder.last_intent,
            "artifact_count": decoder.artifact_count,
            "latest": decoder.latest,
            "abstained": bool(getattr(decoder.latest, "abstained", False)),
        }

    result = st.session_state.get("lab_realtime_result")
    if result is None:
        st.info("Ajuste os parâmetros e rode o loop fechado.")
    else:
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Amostras no buffer", result["samples"])
        col_b.metric("Predição final", str(result["prediction"]))
        col_c.metric("Artefatos", result["artifact_count"])
        if result.get("abstained"):
            st.caption(
                "Abstenção ativa: confiança abaixo do limiar — o cursor fica parado "
                "até o próximo pacote confiável."
            )
        latest = result.get("latest")
        if latest is not None and getattr(latest, "probabilities", None):
            probs = latest.probabilities
            import pandas as pd  # noqa: PLC0415

            st.line_chart(pd.Series(probs, name="probabilidade"), height=200)

    # Center-Out arena
    st.divider()
    st.subheader("Arena Center-Out 2D")
    from nios.neurofeedback import CenterOutTask, neurofeedback_indices  # noqa: PLC0415

    if "lab_centerout" not in st.session_state:
        st.session_state["lab_centerout"] = CenterOutTask(seed=42)
    task = st.session_state["lab_centerout"]
    col_a, col_b = st.columns(2)
    if col_a.button("🎯 Novo alvo", key="lab_co_new"):
        task.start_trial()
    artifact_toggle = col_b.selectbox("Artifact Gate", [False, True], key="lab_co_artifact")
    intent = st.selectbox(
        "Intenção decodificada",
        ["left_hand", "right_hand", "feet", "tongue"],
        key="lab_co_intent",
    )
    if st.button("▶️ Passo", key="lab_co_step"):
        task.update(intent=intent, artifact=artifact_toggle)
    status = task.status()
    arena_html = _arena_svg(status, arena=task.arena, target_radius=task.target_radius)
    st.markdown(arena_html, unsafe_allow_html=True)
    st.caption(
        f"Cursor: {status['cursor']} · Alvo: {status['target']} ({status['target_label']}) · "
        f"Acerto: {status['hit']} · Timeout: {status['timed_out']} · "
        f"Congelado: {status['frozen']}"
    )
    m = task.metrics
    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("ITR (bits/min)", f"{m.itr_bits_per_min:.2f}")
    col_b.metric("Hit Rate", f"{m.hit_rate:.1f}%")
    col_c.metric("Path Efficiency", f"{m.path_efficiency:.3f}")
    col_d.metric("Mean TTT (s)", f"{m.mean_time_to_target:.2f}")
    # Neurofeedback bars
    st.caption("Neurofeedback ERD/ERS + Lateralização")
    window = _synthetic_window("left_hand", mu_amplitude=1.5, noise=0.5)
    idx = neurofeedback_indices(window, STREAM_RATE)
    import pandas as pd  # noqa: PLC0415

    st.bar_chart(
        pd.Series(
            {"Mu": idx["mu"], "Beta": idx["beta"], "Lateralização": idx["lateralization"]},
            name="valor",
        ),
        height=220,
    )


def _motor_demo_scores() -> dict[str, float]:
    """Train a small motor-imagery decoder on synthetic windows (lab demo)."""
    from nios.data.decoders import build_decoder  # noqa: PLC0415

    windows: list[FloatArray] = []
    labels: list[str] = []
    for intent in (LEFT_HAND, RIGHT_HAND):
        for seed in range(4):
            windows.append(_synthetic_window(intent, 1.5, 0.5, seed=seed))
            labels.append(intent)
    epochs = np.stack(windows)
    decoder = build_decoder("bandpower", sampling_rate=STREAM_RATE)
    decoder.fit(epochs, np.asarray(labels))
    probe = _synthetic_window(LEFT_HAND, 1.5, 0.5)
    probabilities = decoder.predict_proba(probe[None, :, :])[0]
    classes = [str(label) for label in np.asarray(decoder.classes_).tolist()]
    return {
        label: float(value)
        for label, value in zip(classes, probabilities, strict=False)
    }


def _demo_flight_session() -> dict[str, Any]:
    """Record a synthetic session and prove its replay is deterministic."""
    from nios.flight_recorder import SessionRecorder, SessionReplayer  # noqa: PLC0415

    recorder = SessionRecorder(STREAM_RATE, metadata={"device": "simulator"})
    recorder.start({"experiment": "flight-recorder-demo"})
    for index in range(12):
        intent = LEFT_HAND if index % 2 == 0 else RIGHT_HAND
        window = _synthetic_window(intent, 1.5, 0.5, seed=index)
        # Per-channel RMS keeps the raw mu attenuation that the decoder uses.
        rms = np.sqrt(np.mean(window**2, axis=1))
        recorder.record_frame(
            rms.tolist(),
            intent,
            confidence=0.9,
            artifact_gate=index == ARTIFACT_FRAME_INDEX,
            timestamp=float(index),
        )
    recording = recorder.stop()
    report = SessionReplayer(recording).verify_determinism(
        lambda channels: (
            LEFT_HAND
            if np.mean(channels[:4]) < np.mean(channels[4:])
            else RIGHT_HAND
        )
    )
    return {"recording": recording, "report": report}


def render_vault_tab() -> None:  # noqa: PLR0912, PLR0915 - painel de demonstração
    """Vault, flight recorder and tamper-evident audit lab (v2.6)."""
    import base64  # noqa: PLC0415
    import json  # noqa: PLC0415
    import tempfile  # noqa: PLC0415

    import pandas as pd  # noqa: PLC0415

    from nios.security import (  # noqa: PLC0415
        NeuralVault,
        TamperEvidentAuditLog,
        VaultError,
        crypto_shred,
    )

    st.subheader("Cofre Criptográfico & Auditoria Imutável")
    st.caption(
        "PBKDF2-HMAC-SHA256 + AES-256-GCM (fail-closed sem cryptography), criptografia "
        "de perfis, crypto shred e cadeia de auditoria encadeada por SHA-256."
    )

    # --- Vault ---------------------------------------------------------
    col_a, col_b = st.columns(2)
    backend = col_a.selectbox(
        "Backend do cofre",
        ["auto", "aes-256-gcm"],
        key="lab_vault_backend",
    )
    password = col_b.text_input(
        "Senha do cofre", value="nios-demo", type="password", key="lab_vault_password"
    )
    if st.button("🔐 Criptografar e verificar perfil", key="lab_vault_run"):
        try:
            vault = NeuralVault(iterations=VAULT_DEMO_ITERATIONS, backend=backend)
        except ValueError as exc:
            st.error(f"Cofre indisponível: {exc}")
        else:
            profile = {
                "user": "demo",
                "bands": {"alpha": 1.0, "beta": 2.0},
                "channels": 4,
            }
            sealed = vault.encrypt_json(profile, password)
            recovered = vault.decrypt_json(sealed, password)
            envelope = json.loads(sealed)
            ciphertext = bytearray(base64.b64decode(envelope["ciphertext"]))
            ciphertext[0] ^= 0xFF
            envelope["ciphertext"] = base64.b64encode(bytes(ciphertext)).decode("ascii")
            tampered = json.dumps(envelope).encode("utf-8")
            detected = False
            try:
                vault.decrypt_json(tampered, password)
            except VaultError:
                detected = True
            st.session_state["lab_vault_result"] = {
                "backend": vault.backend,
                "bytes": len(sealed),
                "roundtrip": recovered == profile,
                "tamper_detected": detected,
            }

    vault_result = st.session_state.get("lab_vault_result")
    if vault_result is None:
        st.info("Criptografe um perfil para inspecionar o envelope autenticado.")
    else:
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Backend", vault_result["backend"])
        col_b.metric("Envelope", f"{vault_result['bytes']} B")
        col_c.metric(
            "Integridade",
            "ok" if vault_result["roundtrip"] else "falhou",
            delta="adulteração detectada" if vault_result["tamper_detected"] else None,
        )
        st.caption(
            "Roundtrip: "
            + ("idêntico" if vault_result["roundtrip"] else "divergente")
            + " · adulteração: "
            + ("detectada" if vault_result["tamper_detected"] else "não detectada")
        )

    # --- Flight recorder ----------------------------------------------
    st.divider()
    st.subheader("Neural Flight Recorder — gravação e replay")
    st.caption(
        "Grava frames de EEG, timestamps, Artifact Gate e intenções; o replay "
        "re-decodifica o sinal bruto e compara com as decisões originais."
    )
    if st.button("⏺ Gravar e replicar sessão sintética", key="lab_flight_run"):
        demo = _demo_flight_session()
        st.session_state["lab_flight_result"] = {
            "frames": [frame.to_dict() for frame in demo["recording"].frames],
            "report": demo["report"].to_dict(),
            "sampling_rate": demo["recording"].sampling_rate,
        }

    flight_result = st.session_state.get("lab_flight_result")
    if flight_result is None:
        st.info("Grave uma sessão para provar a determinismo do replay.")
    else:
        report = flight_result["report"]
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Frames", report["total"])
        col_b.metric("Decisões idênticas", report["matched"])
        col_c.metric("Determinístico", "sim" if report["deterministic"] else "não")
        if report["mismatches"]:
            st.error(f"Divergências nos frames: {report['mismatches']}")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "t": frame["timestamp"],
                        "intenção": frame["intent"],
                        "confiança": round(frame["confidence"], 3),
                        "artifact gate": frame["artifact_gate"],
                    }
                    for frame in flight_result["frames"]
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.caption(
            f"Taxa de amostragem: {flight_result['sampling_rate']:g} Hz · "
            "replay offline sobre o sinal bruto"
        )

    # --- Audit chain ---------------------------------------------------
    st.divider()
    st.subheader("Trilha de Auditoria Encadeada")
    if "lab_audit_log" not in st.session_state:
        log = TamperEvidentAuditLog()
        log.record_consent("operator", "read_only", scope="session")
        log.record_calibration("operator", channels=8, quality=0.95)
        log.record_app_execution("operator", "focus_guard", sandboxed=True)
        log.record_vault_access("operator", "encrypt", path="profile.enc")
        st.session_state["lab_audit_log"] = log
    audit_log = st.session_state["lab_audit_log"]
    verification = audit_log.verify_chain()
    if st.button("🕵️ Simular adulteração do elo 1", key="lab_audit_tamper"):
        audit_log.simulate_tampering(1, {"channels": 0, "quality": 0.0})
        verification = audit_log.verify_chain()
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Registros", len(audit_log))
    col_b.metric("Cadeia", "íntegra" if verification.valid else "rompida")
    col_c.metric(
        "Primeiro elo inválido",
        "—" if verification.broken_at is None else verification.broken_at,
    )
    if not verification.valid:
        st.error(f"Adulteração detectada: {verification.reason}")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "#": entry.index,
                    "evento": entry.event_type,
                    "ator": entry.actor,
                    "prev_hash": entry.prev_hash[:12],
                    "entry_hash": entry.entry_hash[:12],
                }
                for entry in audit_log.entries
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )

    # --- Crypto shred --------------------------------------------------
    st.divider()
    st.subheader("Direito ao Esquecimento Neural")
    if st.button("🧹 Crypto shred de um arquivo temporário", key="lab_shred_run"):
        scratch = Path(tempfile.mkdtemp())
        target = scratch / "neural_profile.bin"
        target.write_bytes(b"neural-profile")
        removed = crypto_shred(target)
        scratch.rmdir()
        st.session_state["lab_shred_result"] = {
            "removed": removed,
            "exists": target.exists(),
        }
    shred_result = st.session_state.get("lab_shred_result")
    if shred_result is not None:
        st.caption(
            "Arquivo destruído: "
            + ("sim" if shred_result["removed"] else "não")
            + " · ainda existe: "
            + ("sim" if shred_result["exists"] else "não")
        )


def render_cli_bridge_tab() -> None:
    """CLI diagnostics and external bridge simulation (v2.7)."""
    import pandas as pd  # noqa: PLC0415

    from nios.bridge import (  # noqa: PLC0415
        NeuralBridgeClient,
        NeuralBridgeServer,
        synthetic_packets,
    )
    from nios.diagnostics import doctor_report  # noqa: PLC0415

    st.subheader("CLI Completa & External Neural Bridge")
    st.caption(
        "Diagnóstico `nios doctor`, comandos com saída JSON e uma bridge HTTP "
        "local (127.0.0.1) para Unity, Web, robótica e IoT."
    )

    report = doctor_report()
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Versão", report["version"])
    col_b.metric(
        "Checks OK",
        f"{sum(1 for check in report['checks'] if check['ok'])}/{len(report['checks'])}",
    )
    col_c.metric("Modelo ONNX", "presente" if report["model"]["present"] else "ausente")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "check": check["check"],
                    "ok": check["ok"],
                    "detalhe": check["detail"],
                }
                for check in report["checks"]
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.caption(
        "Extras: "
        + ", ".join(
            f"{name}={'sim' if present else 'não'}"
            for name, present in report["extras"].items()
        )
    )

    st.divider()
    st.subheader("Bridge local — GET /health · /latest · /history · /stream")
    if st.button("🌐 Simular envio e recebimento", key="lab_bridge_run"):
        server = NeuralBridgeServer(port=0)
        try:
            server.start()
            client = NeuralBridgeClient(server.url)
            for packet in synthetic_packets(4):
                client.publish(packet)
            latest = client.latest()
            history = client.history(3)
            st.session_state["lab_bridge_result"] = {
                "url": server.url,
                "health": client.health(),
                "latest": latest.to_dict() if latest is not None else None,
                "history": [packet.to_dict() for packet in history],
            }
        finally:
            server.stop()

    bridge_result = st.session_state.get("lab_bridge_result")
    if bridge_result is None:
        st.info("Rode a simulação para publicar pacotes e consultar as rotas.")
    else:
        health = bridge_result["health"]
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("URL", bridge_result["url"])
        col_b.metric("Pacotes publicados", health["packets"])
        col_c.metric("Última intenção", health["latest"]["intent"] if health["latest"] else "—")
        st.caption(
            f"status={health['status']} · versão={health['version']} · "
            f"subscribers={health['subscribers']} · auth={health['authenticated']}"
        )
        st.code(
            json.dumps(bridge_result["latest"], indent=2, ensure_ascii=False),
            language="json",
        )
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "seq": packet["sequence_id"],
                        "modalidade": packet["modality"],
                        "intenção": packet["intent"],
                        "confiança": round(packet["confidence"], 3),
                        "artifact gate": packet["artifact_gate"],
                    }
                    for packet in bridge_result["history"]
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )

    st.divider()
    st.subheader("Comandos da CLI")
    st.code(
        "\n".join(
            [
                "nios doctor --json",
                "nios benchmark --json",
                "nios app init ./meu_app --module-id meu_app",
                "nios app validate ./meu_app --json",
                "nios audit verify data/audit.jsonl --json",
                "nios replay session.json --json",
                "nios serve --port 8765 --token senha-segura",
                "nios serve --port 0 --frames 5 --json",
            ]
        ),
        language="bash",
    )


def render_trimodal_tab() -> None:  # noqa: PLR0912, PLR0915 - painel de demonstração
    """SSVEP/CCA, P300/xDAWN and hybrid fusion experiments (v2.5)."""
    import pandas as pd  # noqa: PLC0415

    from nios.data.erp import XDAWNDecoder  # noqa: PLC0415
    from nios.data.hybrid import HybridBCIDecoder  # noqa: PLC0415
    from nios.data.ssvep import DEFAULT_TARGETS, SSVEPCCADecoder  # noqa: PLC0415
    from nios.data.synthetic_bci import (  # noqa: PLC0415
        generate_p300_epoch,
        generate_p300_trials,
        generate_ssvep_signal,
        trials_to_arrays,
    )

    st.subheader("BCI Tri-Modal — SSVEP, P300 e Fusão Híbrida")
    st.caption(
        "CCA zero-shot para SSVEP, xDAWN + LDA para P300 e fusão ponderada "
        "com Imaginação Motora, SSVEP e ERP."
    )

    # --- SSVEP ---------------------------------------------------------
    col_a, col_b, col_c = st.columns(3)
    target = col_a.selectbox(
        "Frequência-alvo SSVEP (Hz)", list(DEFAULT_TARGETS), key="lab_ssvep_target"
    )
    duration = col_b.slider("Janela SSVEP (s)", 1.0, 4.0, 2.0, 0.5, key="lab_ssvep_duration")
    noise = col_c.slider("Ruído SSVEP (µV)", 0.0, 6.0, 1.5, 0.5, key="lab_ssvep_noise")

    if st.button("▶️ Decodificar SSVEP (CCA)", key="lab_ssvep_run"):
        epoch = generate_ssvep_signal(
            float(target),
            duration_seconds=float(duration),
            noise_uv=float(noise),
            seed=42,
        )
        result = SSVEPCCADecoder().decode(epoch)
        st.session_state["lab_ssvep_result"] = {
            "target": float(target),
            "predicted": result.frequency,
            "label": result.label,
            "confidence": result.confidence,
            "margin": result.margin,
            "correlations": dict(result.correlations),
            "correct": result.frequency == float(target),
        }

    ssvep_result = st.session_state.get("lab_ssvep_result")
    if ssvep_result is None:
        st.info("Rode a decodificação SSVEP para ver as correlações por alvo.")
    else:
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Frequência predita", ssvep_result["label"])
        col_b.metric("Confiança", f"{ssvep_result['confidence']:.3f}")
        col_c.metric("Margem", f"{ssvep_result['margin']:.3f}")
        st.caption(
            f"Alvo {ssvep_result['target']:g} Hz · acerto: "
            f"{'sim' if ssvep_result['correct'] else 'não'}"
        )
        correlations = ssvep_result["correlations"]
        st.dataframe(
            pd.DataFrame(
                [
                    {"Alvo (Hz)": label, "Correlação CCA": round(value, 4)}
                    for label, value in correlations.items()
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.bar_chart(pd.Series(correlations, name="correlação"), height=220)

    # --- P300 ----------------------------------------------------------
    st.divider()
    st.subheader("P300/ERP — xDAWN + LDA")
    col_a, col_b = st.columns(2)
    trials_per_class = int(
        col_a.slider("Trials por classe (P300)", 4, 20, 10, 1, key="lab_erp_trials")
    )
    erp_noise = col_b.slider("Ruído P300 (µV)", 0.0, 5.0, 2.0, 0.5, key="lab_erp_noise")

    if st.button("▶️ Treinar xDAWN e avaliar", key="lab_erp_run"):
        trials = generate_p300_trials(
            trials_per_class=trials_per_class,
            noise_uv=float(erp_noise),
            seed=7,
        )
        epochs, labels = trials_to_arrays(trials)
        label_array = np.asarray(labels)
        train_idx: list[int] = []
        test_idx: list[int] = []
        for label in np.unique(label_array):
            class_idx = np.flatnonzero(label_array == label)
            cut = max(1, round(len(class_idx) * 0.6))
            train_idx.extend(class_idx[:cut].tolist())
            test_idx.extend(class_idx[cut:].tolist())

        decoder = XDAWNDecoder(n_filters=2, sampling_rate=STREAM_RATE)
        decoder.fit(epochs[train_idx], label_array[train_idx])
        report = decoder.evaluate(epochs[test_idx], label_array[test_idx])
        demo = generate_p300_epoch(True, noise_uv=float(erp_noise), seed=99)
        score = float(decoder.decision_scores(demo[None, :, :])[0])
        st.session_state["lab_erp_result"] = {
            "accuracy": report["accuracy"],
            "p_target": score,
            "n_filters": report["n_filters"],
            "n_epochs": report["n_epochs"],
            "test_epochs": len(test_idx),
        }
        st.session_state["lab_erp_scores"] = {
            "erp_target": score,
            "erp_non_target": 1.0 - score,
        }

    erp_result = st.session_state.get("lab_erp_result")
    if erp_result is None:
        st.info("Treine o xDAWN para ver a acurácia fora da amostra.")
    else:
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("Acurácia balanceada", f"{erp_result['accuracy']:.3f}")
        col_b.metric("P(target) demo", f"{erp_result['p_target']:.3f}")
        col_c.metric("Filtros xDAWN", erp_result["n_filters"])
        st.caption(
            f"{erp_result['n_epochs']} epochs de treino · "
            f"{erp_result['test_epochs']} epochs de teste"
        )

    # --- Fusão híbrida -------------------------------------------------
    st.divider()
    st.subheader("Fusão Híbrida — Motor + SSVEP + P300")
    st.caption(
        "Cada modalidade é normalizada; os pesos são renormalizados sobre as "
        "modalidades ativas (peso 0 desativa)."
    )
    col_a, col_b, col_c = st.columns(3)
    weight_motor = col_a.slider("Peso Imaginação Motora", 0.0, 1.0, 0.5, 0.1, key="lab_w_motor")
    weight_ssvep = col_b.slider("Peso SSVEP", 0.0, 1.0, 0.3, 0.1, key="lab_w_ssvep")
    weight_erp = col_c.slider("Peso P300", 0.0, 1.0, 0.2, 0.1, key="lab_w_erp")

    if st.button("▶️ Fundir modalidades", key="lab_hybrid_run"):
        if ssvep_result is None or "lab_erp_scores" not in st.session_state:
            st.info("Rode primeiro a decodificação SSVEP e o treino P300.")
        else:
            weights = {
                "motor": float(weight_motor),
                "ssvep": float(weight_ssvep),
                "erp": float(weight_erp),
            }
            try:
                hybrid = HybridBCIDecoder(weights=weights)
            except ValueError as exc:
                st.error(f"Pesos inválidos: {exc}")
            else:
                ssvep_scores = {
                    f"ssvep_{label}": float(value) ** 2
                    for label, value in ssvep_result["correlations"].items()
                }
                decision = hybrid.fuse(
                    {
                        "motor": _motor_demo_scores(),
                        "ssvep": ssvep_scores,
                        "erp": st.session_state["lab_erp_scores"],
                    }
                )
                st.session_state["lab_hybrid_result"] = decision.to_dict()

    hybrid_result = st.session_state.get("lab_hybrid_result")
    if hybrid_result is None:
        st.info("Rode a fusão para combinar as três modalidades.")
    else:
        col_a, col_b = st.columns(2)
        col_a.metric("Decisão fundida", hybrid_result["label"])
        col_b.metric("Confiança", f"{hybrid_result['confidence']:.3f}")
        st.caption(
            "Modalidades ativas: " + ", ".join(hybrid_result["active_modalities"])
        )
        st.dataframe(
            pd.DataFrame(
                [
                    {"Rótulo": label, "Escore fundido": round(score, 4)}
                    for label, score in sorted(hybrid_result["scores"].items())
                ]
            ),
            use_container_width=True,
            hide_index=True,
        )
        st.bar_chart(pd.Series(hybrid_result["scores"], name="escore"), height=220)


def render_marketplace_tab() -> None:
    """Inspect, install and execute official Neural Apps."""
    import tempfile  # noqa: PLC0415

    from nios.marketplace import (  # noqa: PLC0415
        BUILTIN_APP_IDS,
        MarketplaceManager,
        ModuleRegistry,
        builtin_app_manifest,
        install_builtin_apps,
        validate_builtin_apps,
    )
    from nios.types import CognitiveDomain, CognitivePacket  # noqa: PLC0415

    st.subheader("Ecossistema de Módulos — Neural Apps")
    st.caption(
        "Manifesto, consentimento, checksum SHA-256 e execução real no "
        "SubprocessSandbox."
    )
    module_id = st.selectbox("Neural App", list(BUILTIN_APP_IDS), key="lab_app_module")
    manifest = builtin_app_manifest(module_id)
    validation = validate_builtin_apps()[module_id]
    st.code(json.dumps(manifest.to_dict(), ensure_ascii=False, indent=2), language="json")
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Checksum SHA-256", validation.checksum[:16])
    col_b.metric("Consentimento", manifest.required_consent)
    col_c.metric("Válido", "sim" if validation.ok else "não")
    if validation.errors:
        st.error("; ".join(validation.errors))

    consent = st.selectbox(
        "Consentimento da sessão",
        ["read_only", "write_only", "full"],
        key="lab_app_consent",
    )
    intent = st.selectbox(
        "Intenção (4 classes)",
        ["left_hand", "right_hand", "feet", "tongue"],
        key="lab_app_intent",
    )
    artifact_gate = st.selectbox(
        "Artifact Gate", ["inativo", "ativo"], key="lab_app_artifact"
    )
    if st.button("▶️ Instalar e executar no sandbox", key="lab_app_run"):
        root = Path(tempfile.mkdtemp(prefix="nios_market_"))
        registry = ModuleRegistry(str(root / "registry.json"))
        manager = MarketplaceManager(registry, modules_path=str(root / "modules"))
        installed = install_builtin_apps(manager)
        context = {
            "intent": intent,
            "position": 0,
            "bands": {"alpha": 1.0, "beta": 2.0, "theta": 0.5},
            "artifact_gate": artifact_gate == "ativo",
        }
        packet = CognitivePacket(
            intent=intent,
            domain=CognitiveDomain.MARKETPLACE,
            context=context,
            consent_level=ConsentLevel(consent),
        )
        response = manager.execute_module(module_id, packet, user_id="dashboard")
        st.session_state["lab_app_result"] = {
            "installed": installed.get(module_id, False),
            "content": response.content,
            "confidence": response.confidence,
            "sandbox": response.metadata.get("sandbox", ""),
        }

    result = st.session_state.get("lab_app_result")
    if result is None:
        st.info("Selecione um app e execute para testar o sandbox.")
    else:
        st.metric("Confiança", f"{result['confidence']:.2f}")
        st.caption(
            f"Instalado: {result['installed']} · sandbox: {result['sandbox'] or 'n/a'}"
        )
        st.code(result["content"] or "sem conteúdo")


render_apps_tab = render_marketplace_tab
render_ecosystem_tab = render_marketplace_tab


render_closed_loop_tab = render_realtime_tab
render_continuous_tab = render_realtime_tab
render_realtime_loop_tab = render_realtime_tab
render_neurofeedback_tab = render_realtime_tab


def render_reach_tab() -> None:  # noqa: PLR0915
    """Headset profiles, signal harmonization, BIDS and SDK generation (v2.8)."""
    import numpy as np  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415

    from nios.bridge import generate_client_sdk  # noqa: PLC0415
    from nios.flight_recorder import RecorderFrame, SessionRecording  # noqa: PLC0415
    from nios.hardware_profiles import (  # noqa: PLC0415
        SignalHarmonizer,
        list_headset_profiles,
    )
    from nios.interop import export_bids_session  # noqa: PLC0415

    st.subheader("Alcance Universal — Headsets, BIDS & SDKs")
    st.caption(
        "Qualquer headset no formato do decodificador, sessões em EEG-BIDS e "
        "clientes gerados para Unity/Web/.NET."
    )
    profiles = list_headset_profiles()
    st.caption(
        "Perfis de montagem; não validados em hardware físico. "
        "perfil de montagem; não validado em hardware físico."
    )
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Perfis", len(profiles))
    col_b.metric("Máx. canais", max(profile.num_channels for profile in profiles))
    rates = [profile.sampling_rate for profile in profiles]
    col_c.metric("Faixa de taxa", f"{min(rates):g}-{max(rates):g} Hz")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "perfil": profile.profile_id,
                    "nome": profile.name,
                    "canais": profile.num_channels,
                    "taxa (Hz)": profile.sampling_rate,
                    "referência": profile.reference,
                    "hardware_validated": profile.hardware_validated,
                    "disclaimer": profile.disclaimer,
                }
                for profile in profiles
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.divider()
    st.subheader("Harmonizador de sinal (notch + reamostragem + qualidade)")
    selected = st.selectbox(
        "Headset de origem", [profile.profile_id for profile in profiles]
    )
    profile = next(item for item in profiles if item.profile_id == selected)
    rng = np.random.default_rng(7)
    samples = int(profile.sampling_rate * 2)
    raw = rng.normal(0.0, 15.0, (profile.num_channels, samples))
    raw += 25.0 * np.sin(
        2.0 * np.pi * 60.0 * np.arange(samples) / profile.sampling_rate
    )
    raw[0] = 0.0
    raw[1] = np.where(np.arange(samples) % 2 == 0, 500.0, -500.0)
    harmonized = SignalHarmonizer(
        profile, target_rate=250.0, mains_freq=60.0
    ).harmonize(raw)
    topographic_warning = harmonized.metadata.get("topographic_warning")
    if topographic_warning:
        st.warning(str(topographic_warning))
    col_a, col_b, col_c = st.columns(3)
    col_a.metric("Shape final", f"{harmonized.shape[0]}x{harmonized.shape[1]}")
    col_b.metric("Taxa alvo", f"{harmonized.sampling_rate:g} Hz")
    col_c.metric(
        "Eletrodos OK",
        f"{sum(quality.ok for quality in harmonized.quality)}/{len(harmonized.quality)}",
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "canal": quality.channel,
                    "status": quality.status,
                    "rms (uV)": round(quality.rms_uv, 2),
                    "mains ratio": round(quality.mains_ratio, 3),
                    "detalhe": quality.detail,
                }
                for quality in harmonized.quality
            ]
        ),
        use_container_width=True,
        hide_index=True,
    )
    st.code(
        json.dumps(harmonized.quality[0].to_dict(), indent=2, ensure_ascii=False),
        language="json",
    )

    st.divider()
    st.subheader("Export EEG-BIDS")
    frame_count = min(8, harmonized.shape[1])
    frames = tuple(
        RecorderFrame(
            timestamp=index / harmonized.sampling_rate,
            channels=[float(value) for value in harmonized.data[:, index]],
            intent=("left_hand", "right_hand")[index % 2],
            confidence=0.8,
            artifact_gate=index % 4 == 0,
        )
        for index in range(frame_count)
    )
    recording = SessionRecording(
        session_id="lab-bids-demo",
        sampling_rate=harmonized.sampling_rate,
        started_at=0.0,
        ended_at=frame_count / harmonized.sampling_rate,
        frames=frames,
    )
    with tempfile.TemporaryDirectory() as scratch:
        export = export_bids_session(
            recording, scratch, subject_id="07", session_id="02", task="motor"
        )
        files = sorted(
            str(path.relative_to(export.root)).replace("\\", "/")
            for path in Path(export.root).rglob("*")
            if path.is_file()
        )
        st.code("\n".join(files), language="text")
        st.json(json.loads(export.sidecar_file.read_text(encoding="utf-8")))

    st.divider()
    st.subheader("SDKs multi-plataforma (OpenAPI 3.1)")
    target = st.selectbox("Linguagem do cliente", ["typescript", "csharp", "python"])
    bundle = generate_client_sdk(target, base_url="http://127.0.0.1:8765")
    filename, content = next(iter(bundle.files.items()))
    st.caption(f"{filename} · {len(content.splitlines())} linhas · base {bundle.base_url}")
    st.code(content[:1500], language=target)


def render_cognitive_protocols_tab() -> None:
    """10ª aba: estados cognitivos passivos + protocolos clínicos (v2.9)."""
    import streamlit as st  # noqa: PLC0415

    st.subheader("Estados cognitivos passivos")
    st.caption(
        "Índices derivados de EEG (atenção, engajamento, relaxamento, "
        "coerência, estresse, sonolência) — decodificação passiva."
    )
    try:
        from nios import CognitiveStateDecoder, generate_cognitive_trials  # noqa: PLC0415

        trials = generate_cognitive_trials(trials_per_state=1, seed=42)
        trial = trials[0]
        result = CognitiveStateDecoder(sampling_rate=250.0).decode(trial.data)
        st.json(result.to_dict())
    except Exception as exc:
        st.warning(f"CognitiveStateDecoder indisponível: {exc}")

    st.subheader("Protocolos clínicos")
    try:
        from nios import list_protocols  # noqa: PLC0415

        for proto in list_protocols():
            st.markdown(
                f"- **{proto.protocol_id}** — {proto.name} "
                f"({proto.session_duration_seconds:.0f}s)"
            )
    except Exception as exc:
        st.warning(f"Protocolos indisponíveis: {exc}")


def render_hybrid_bci_tab() -> None:
    """Hybrid BCI demo: SSVEP selects the menu target, motor imagery navigates Center-Out."""
    st.subheader("BCI Híbrido — SSVEP (seleção) + Imagética Motora (navegação)")
    st.caption(
        "SSVEP seleciona o alvo do menu com alta precisão zero-shot; "
        "a Imagética Motora move o cursor na arena Center-Out."
    )
    from nios.data.hybrid import HybridModeSelector  # noqa: PLC0415
    from nios.data.ssvep import DEFAULT_TARGETS, SSVEPCCADecoder  # noqa: PLC0415
    from nios.data.synthetic_bci import generate_ssvep_signal  # noqa: PLC0415
    from nios.neurofeedback import CenterOutTask  # noqa: PLC0415

    col_a, col_b = st.columns(2)
    target = col_a.selectbox("Alvo SSVEP (Hz)", list(DEFAULT_TARGETS), key="lab_hyb_ssvep_target")
    motor_intent = col_b.selectbox(
        "Intenção motora", ["left_hand", "right_hand"], key="lab_hyb_motor_intent"
    )

    if st.button("▶️ Rodar pipeline híbrido", key="lab_hyb_run"):
        epoch = generate_ssvep_signal(float(target), duration_seconds=2.0, noise_uv=1.5, seed=42)
        ssvep = SSVEPCCADecoder().decode(epoch)
        mode = HybridModeSelector().choose(
            ssvep=(str(ssvep.frequency), float(ssvep.confidence)),
            motor=(str(motor_intent), 0.8),
        )
        task = CenterOutTask(seed=42)
        task.start_trial()
        for _ in range(5):
            task.update(intent=motor_intent, artifact=False)
        status = task.status()
        st.session_state["lab_hyb_result"] = {
            "ssvep_target": float(target),
            "ssvep_selected": float(ssvep.frequency),
            "ssvep_confidence": float(ssvep.confidence),
            "ssvep_correct": bool(ssvep.frequency == float(target)),
            "motor_intent": motor_intent,
            "cursor": status["cursor"],
            "hit": status["hit"],
            "itr": float(task.metrics.itr_bits_per_min),
            "mode": mode.mode,
            "mode_label": mode.label,
            "mode_reason": mode.reason,
        }

    result = st.session_state.get("lab_hyb_result")
    if result is None:
        st.info("Rode o pipeline híbrido para combinar seleção SSVEP com navegação motora.")
    else:
        col_a, col_b, col_c = st.columns(3)
        col_a.metric("SSVEP selecionado", f"{result['ssvep_selected']:g} Hz")
        col_b.metric("Confiança SSVEP", f"{result['ssvep_confidence']:.3f}")
        col_c.metric("Acerto seleção", "sim" if result["ssvep_correct"] else "não")
        st.caption(
            f"Motor: {result['motor_intent']} · cursor {result['cursor']} · "
            f"hit {result['hit']} · ITR {result['itr']:.2f} · "
            f"modo escolhido: {result['mode']} ({result['mode_label']}, "
            f"{result['mode_reason']})"
        )


def render() -> None:
    """Render the whole lab as tabs."""
    st.title("🧪 Neural Research Lab")
    st.markdown(
        "Visualização de EEG real, validação estatística dos benchmarks e "
        "inferência com o artefato ONNX versionado."
    )
    tab_names = [
        "🌊 Visualização de EEG",
        "📊 Benchmark & Validação",
        "⚡ Inferência ao Vivo",
        "🔁 Loop Fechado",
        "🧩 Ecossistema",
        "🧠 Tri-Modal",
        "🔐 Cofre & Flight Recorder",
        "🌐 CLI & Bridge Externa",
        "🌍 Alcance & Interop (BIDS / Headsets / SDKs)",
        "🧠 Estados Cognitivos & Protocolos",
        "🔗 Sequências & Gramática Neural",
        "⚡ Híbrido (SSVEP+Motor)",
        "🧠 Meta-Escalonador",
    ]
    (
        tab_eeg,
        tab_bench,
        tab_infer,
        tab_realtime,
        tab_apps,
        tab_trimodal,
        tab_vault,
        tab_bridge,
        tab_reach,
        tab_cog,
        tab_grammar,
        tab_hybrid,
        tab_meta,
    ) = st.tabs(tab_names)
    with tab_eeg:
        render_eeg_tab()
    with tab_bench:
        render_benchmark_tab()
    with tab_infer:
        render_inference_tab()
    with tab_realtime:
        render_realtime_tab()
    with tab_apps:
        render_marketplace_tab()
    with tab_trimodal:
        render_trimodal_tab()
    with tab_vault:
        render_vault_tab()
    with tab_bridge:
        render_cli_bridge_tab()
    with tab_reach:
        render_reach_tab()
    with tab_cog:
        render_cognitive_protocols_tab()
    with tab_grammar:
        render_grammar_tab()
    with tab_hybrid:
        render_hybrid_bci_tab()
    with tab_meta:
        render_meta_scheduler_tab()


def render_grammar_tab() -> None:
    """Render the neural grammar buffer/rules tab (v2.10)."""
    import streamlit as st  # noqa: PLC0415

    st.subheader("🔗 Sequências & Gramática Neural")
    st.markdown(
        "Buffer circular de intenções recentes, regras ativas e detecção de padrões."
    )
    from nios.grammar import PRESET_RULES  # noqa: PLC0415

    st.markdown("**Regras ativas**")
    for rule in PRESET_RULES:
        st.write(f"- `{rule.name}`: {rule.pattern} → {rule.action} ({rule.window_seconds}s)")


def render_meta_scheduler_tab() -> None:  # noqa: PLR0912, PLR0915
    """Widget do Meta-Escalonador de Decodificadores (v2.13).

    Visualiza a arbitragem entre decodificadores concorrentes: barras de
    score por decodificador, vencedor, motivo do chaveamento e histórico
    de trocas.
    """
    from nios.kernel import MetaDecoderScheduler  # noqa: PLC0415
    from nios.kernel.meta_scheduler import ArbitrationPolicy  # noqa: PLC0415
    from nios.types import ConsentLevel  # noqa: PLC0415

    st.subheader("Meta-Escalonador de Decodificadores")
    st.caption(
        "Arbitragem entre decodificadores concorrentes (motor, SSVEP, "
        "linguagem, fallback) com scores, vencedor e histórico de trocas."
    )

    def _demo_handler(label: str, confidence: float) -> Any:
        def _fn(_context: Any) -> tuple[str, float]:
            return (label, confidence)

        return _fn

    if "meta_scheduler_instance" not in st.session_state:
        sched = MetaDecoderScheduler(policy=ArbitrationPolicy.WINNER_TAKE_ALL)
        sched.register(
            "motor_imagery",
            _demo_handler("left_hand", 0.7),
            expected_latency_ms=25.0,
            weight=1.0,
            abstention_threshold=0.3,
            min_consent=ConsentLevel.READ_ONLY,
        )
        sched.register(
            "ssvep_cca",
            _demo_handler("ssvep_10", 0.85),
            expected_latency_ms=40.0,
            weight=0.9,
            min_consent=ConsentLevel.READ_ONLY,
        )
        sched.register(
            "language_slm",
            _demo_handler("focus", 0.6),
            expected_latency_ms=15.0,
            weight=0.8,
            min_consent=ConsentLevel.READ_ONLY,
        )
        sched.register(
            "heuristic_fallback",
            _demo_handler("idle_observe", 0.4),
            expected_latency_ms=5.0,
            weight=0.5,
            min_consent=ConsentLevel.READ_ONLY,
        )
        st.session_state["meta_scheduler_instance"] = sched
        st.session_state["meta_arbitration_history"] = []

    sched = st.session_state["meta_scheduler_instance"]

    policy_options = [p.value for p in ArbitrationPolicy]
    policy_value = st.selectbox(
        "Política de arbitragem", policy_options, key="meta_policy"
    )
    consent_options = ["read_only", "write_only", "full"]
    consent_value = st.selectbox(
        "Consentimento da sessão", consent_options, key="meta_consent"
    )
    budget = float(
        st.slider("Orçamento de latência (ms)", 10.0, 200.0, 100.0, 5.0, key="meta_budget")
    )

    col_a, col_b = st.columns(2)
    run_button = col_a.button("▶️ Arbitrar decodificadores", key="meta_run")
    reset_button = col_b.button("🧹 Limpar histórico", key="meta_reset")

    if reset_button:
        st.session_state["meta_arbitration_history"] = []
        st.session_state.pop("meta_scheduler_result", None)
        st.session_state.pop("meta_result", None)
        st.session_state.pop("lab_meta_result", None)
        if hasattr(st, "rerun"):
            st.rerun()

    if run_button:
        try:
            consent = ConsentLevel(consent_value)
        except ValueError:  # pragma: no cover
            consent = ConsentLevel.READ_ONLY
        policy = ArbitrationPolicy.from_value(policy_value)
        result = sched.arbitrate(
            "meta_demo_context",
            consent=consent,
            policy=policy,
            budget_ms=budget,
        )
        st.session_state["meta_scheduler_result"] = result
        st.session_state["meta_result"] = result
        st.session_state["lab_meta_result"] = result
        if getattr(result, "winner", None) is not None:
            try:
                sched.record_execution(result.winner)
            except Exception:  # noqa: S110
                pass
        history = list(st.session_state.get("meta_arbitration_history", []))
        history.append(
            {
                "vencedor": result.winner,
                "intenção": result.intent,
                "confiança": round(float(result.confidence or 0.0), 3),
                "política": result.decision,
                "bloqueados": list(result.blocked),
                "abstidos": list(result.abstained),
            }
        )
        st.session_state["meta_arbitration_history"] = history[-50:]

    result = st.session_state.get("meta_scheduler_result")
    if result is None:
        st.info("Ajuste os parâmetros e rode a arbitragem.")
        return

    col1, col2, col3 = st.columns(3)
    col1.metric("Vencedor", str(result.winner) if result.winner else "nenhum")
    col2.metric("Intenção", str(result.intent) if result.intent else "—")
    col3.metric("Confiança", f"{float(result.confidence or 0.0):.3f}")

    st.caption(
        f"Política: {result.decision} · bloqueados: {result.blocked or 'nenhum'} · "
        f"abstidos: {result.abstained or 'nenhum'} · "
        f"motivo do chaveamento: "
        + ("consentimento insuficiente" if result.blocked else "maior score")
    )

    st.subheader("🧭 Explicações de bloqueio e abstenção")
    explanations = getattr(result, "explanations", None) or {}
    if isinstance(explanations, dict) and explanations:
        explanation_rows = [
            {
                "Decodificador": name,
                "Decisão": explanation.get("decision", ""),
                "Motivo": explanation.get("reason", ""),
                "Gate": explanation.get("gate", ""),
                "Detalhes": json.dumps(
                    explanation.get("details", {}), ensure_ascii=False, sort_keys=True
                ),
            }
            for name, explanation in explanations.items()
            if isinstance(explanation, dict)
        ]
        if explanation_rows:
            st.dataframe(explanation_rows, hide_index=True)
            first = explanations[next(iter(explanations))]
            if isinstance(first, dict):
                st.caption(f"Método declarado: {first.get('method', '')}")
            st.caption("Contribuição por canal/banda fica como diagnóstico futuro.")
        else:
            st.caption("Nenhuma explicação disponível.")
    else:
        st.caption("Nenhuma abstenção ou bloqueio na última arbitragem.")

    # Barras de score por decodificador
    score_rows = [
        {"Decodificador": name, "Score": float(score)}
        for name, score in (result.scores or {}).items()
    ]
    if score_rows:
        st.bar_chart(score_rows, x="Decodificador", y="Score", height=260)
        st.dataframe(score_rows, hide_index=True)
    else:
        st.info("Sem scores disponíveis.")

    st.divider()
    st.subheader("Histórico de trocas")
    history = st.session_state.get("meta_arbitration_history", [])
    if not history:
        st.info("Nenhuma arbitragem executada ainda.")
    else:
        st.dataframe(history, hide_index=True)
        # Resumo de trocas de vencedor
        winners = [h.get("vencedor") for h in history]
        switches = sum(1 for i in range(1, len(winners)) if winners[i] != winners[i - 1])
        st.caption(f"Arbitragens: {len(history)} · trocas de vencedor: {switches}")

    st.divider()
    st.subheader("Decodificadores registrados")
    dec_rows = [
        {
            "Nome": d.name,
            "Domínio": getattr(d.domain, "value", str(d.domain)),
            "Latência (ms)": d.expected_latency_ms,
            "Peso": d.weight,
            "Limiar abstenção": d.abstention_threshold,
        }
        for d in sched.decoders
    ]
    if dec_rows:
        st.dataframe(dec_rows, hide_index=True)
    st.divider()
    st.subheader("Orçamento de custo e energia")
    _budget_stats: dict[str, Any] = {}
    try:
        _budget_stats = sched.budget_stats()
    except Exception:
        _budget_stats = {}
    _b1, _b2, _b3 = st.columns(3)
    _b1.metric("Custo da Sessão ($)", f"{float(_budget_stats.get('spent_usd', 0.0)):.4f}")
    _b2.metric(
        "Energia Consumida (mJ / Joules)", f"{float(_budget_stats.get('spent_mj', 0.0)):.2f}"
    )
    _b3.metric(
        "Taxa de Chamadas Locais vs. Nuvem",
        f"{int(_budget_stats.get('local_calls', 0))} / {int(_budget_stats.get('cloud_calls', 0))}",
    )
    _remaining_pct = float(_budget_stats.get("remaining_usd_pct", 100.0))
    if _remaining_pct <= 0:
        st.error("Orçamento de custo esgotado.")
    elif _remaining_pct < 20:  # noqa: PLR2004
        st.warning("Orçamento de custo próximo do limite.")

    st.json(
        {
            "metrics": sched.metrics(),
            "winner": result.winner,
            "scores": result.scores,
        }
    )


# Aliases para compatibilidade com nomes esperados por testes/páginas.
render_meta_tab = render_meta_scheduler_tab
render_meta_decoder_tab = render_meta_scheduler_tab
render_meta_decoder_scheduler_tab = render_meta_scheduler_tab
render_decoder_scheduler_tab = render_meta_scheduler_tab
render_decoders_tab = render_meta_scheduler_tab
render_arbitration_tab = render_meta_scheduler_tab
render_meta_escalador_tab = render_meta_scheduler_tab
render_meta_escalonador_tab = render_meta_scheduler_tab
render_meta_escalador = render_meta_scheduler_tab
