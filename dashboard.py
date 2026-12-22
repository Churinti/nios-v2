# NIOS_v2/dashboard.py — Painel de Controle do NIOS v2.0
"""NIOS v2.0 - Painel de Controle.

Painel Streamlit para operar os componentes do NIOS:

- Kernel Cognitivo: iniciar/parar/reiniciar e distribuição de roteamento por alvo
- Neural Firewall: políticas, teste de sandbox, auditoria com verificação de integridade
- Cognitive Bus: assinaturas por domínio, publicação e histórico de mensagens
- Silicon Memory FS: armazenar, recuperar e filtrar memórias
- Identity Manager: registro de usuários e memórias
- Marketplace: catálogo, instalação e remoção de módulos
- Camada de Tradução Neural: calibração e taxa de aprendizado
- Driver BCI: conexão e leitura de sinal simulado
- Simulador: geração de lotes de pacotes (kernel + firewall)
- Relatórios: exportação de métricas (JSON), auditoria (TXT) e pacotes (CSV)

Os componentes são criados uma única vez por processo (``st.cache_resource``),
portanto sobrevivem a recarregamentos do navegador.
"""

# ruff: noqa: E402, RUF001  (sys.path antes dos imports de `nios`; emojis da UI)
from __future__ import annotations

import csv
import hashlib
import html
import inspect
import io
import json
import logging
import re
import sys
from collections.abc import Callable
from dataclasses import dataclass, field, fields, is_dataclass
from datetime import datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

# Permite rodar sem `pip install -e .`: se existir ./src, ele entra no caminho de imports.
_SRC_DIR = Path(__file__).resolve().parent / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

import numpy as np
import streamlit as st

from nios.bus import CognitiveBus
from nios.calibration import (
    GuidedCalibrationProtocol,
    calibrate_from_protocol,
    load_subject_profile,
    save_subject_profile,
)
from nios.drivers.lsl import LSLReceiver
from nios.drivers.simulated import SimulatedBCIDriver
from nios.flight_recorder import SessionRecorder, SessionRecording, SessionReplayer
from nios.identity import IdentityManager, MemoryRegistration
from nios.kernel import CognitiveKernel
from nios.marketplace.manager import MarketplaceManager
from nios.marketplace.registry import CognitiveModule, ModuleRegistry
from nios.memory.smfs import SiliconMemoryFS
from nios.modules.language import LanguageModule
from nios.neural_api import NeuralAPI
from nios.security.audit_chain import TamperEvidentAuditLog
from nios.security.neural_firewall import NeuralFirewall
from nios.types import (
    CognitiveDomain,
    CognitivePacket,
    ConsentLevel,
    ExecutionTarget,
    FirewallPolicy,
    FirewallRule,
    MemoryEntry,
    MemorySource,
    NeuralSignal,
)

# ---------------------------------------------------------------------------
# Constantes
# ---------------------------------------------------------------------------
APP_VERSION = "2.0.1"
MAX_ALERTS = 50
MAX_PACKET_HISTORY = 500
BASE_DIR = Path(__file__).resolve().parent
MEMORY_PATH = BASE_DIR / "data" / "memory"
LANGUAGE_MODEL_PATH = BASE_DIR / "models" / "language_slm.onnx"
LANGUAGE_MODEL_PATH_V2 = BASE_DIR / "models" / "language_slm_v2.onnx"

# Tempo de sinal lido do BCI para recalibrar o EA da sessão.
# Validação nos 9 sujeitos do BNCI2014_001: 2 s dava kappa mínimo -0,46;
# com 20 s a média sobe para acurácia 0,68 e kappa 0,37.
EA_CALIBRATION_SECONDS = 20.0
EA_MIN_SAMPLES = 8
GUIDED_PROTOCOL_KEY = "guided_calibration_protocol"
CALIBRATION_REPORT_KEY = "calibration_report"
DEFAULT_CALIBRATION_REPORT = BASE_DIR / "data" / "calibration_report.json"

MODULE_NAME_RE = re.compile(r"^[A-Za-z0-9_-]{2,64}$")
VERSION_RE = re.compile(r"^\d+\.\d+\.\d+(?:[-+][0-9A-Za-z.-]+)?$")

ALERT_ICONS = {"INFO": "ℹ️", "SUCCESS": "✅", "WARNING": "⚠️", "ERROR": "❌"}

PACKET_COLUMNS = {
    "timestamp": "Hora",
    "packet_id": "ID",
    "domain": "Domínio",
    "intent": "Intenção",
    "consent": "Consentimento",
    "confidence": "Confiança",
    "priority": "Prioridade",
    "target": "Alvo",
    "reason": "Razão do roteamento",
    "latency_ms": "Latência (ms)",
    "authorized": "Autorizado",
}

logger = logging.getLogger("nios.dashboard")

# O parâmetro `use_container_width` foi substituído por `width="stretch"` nas
# versões novas do Streamlit. Detectamos o que a versão instalada aceita.
_NEW_WIDTH_API = "width" in inspect.signature(st.button).parameters
STRETCH: dict[str, Any] = (
    {"width": "stretch"} if _NEW_WIDTH_API else {"use_container_width": True}
)

# ---------------------------------------------------------------------------
# Configuração da página (deve ser o primeiro comando Streamlit)
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="NIOS v2.0 - Painel de Controle",
    page_icon="🎛️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Cores semitransparentes funcionam nos temas claro e escuro.
st.markdown(
    """
    <style>
    .control-card {
        background: rgba(128, 128, 128, 0.10);
        border: 1px solid rgba(128, 128, 128, 0.35);
        border-radius: 8px;
        padding: 0.75rem 1rem;
        margin: 0.5rem 0;
    }
    .status-online  { color: #10b981; font-weight: 700; }
    .status-offline { color: #ef4444; font-weight: 700; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---------------------------------------------------------------------------
# Componentes do sistema
# ---------------------------------------------------------------------------
@dataclass
class System:
    """Agrupa os componentes do NIOS usados pelo painel."""

    kernel: CognitiveKernel
    firewall: NeuralFirewall
    bus: CognitiveBus
    smfs: SiliconMemoryFS
    identity: IdentityManager
    registry: ModuleRegistry
    marketplace: MarketplaceManager
    language: LanguageModule
    neural_api: NeuralAPI
    bci: SimulatedBCIDriver
    audit_log: TamperEvidentAuditLog = field(default_factory=TamperEvidentAuditLog)


@st.cache_resource(show_spinner="Inicializando componentes do NIOS...")
def build_system() -> System:
    """Cria e inicializa os componentes uma única vez por processo."""
    kernel = CognitiveKernel()
    kernel.start()

    bus = CognitiveBus()
    language = LanguageModule(
        model_path=str(LANGUAGE_MODEL_PATH),
        model_path_v2=str(LANGUAGE_MODEL_PATH_V2),
    )
    language.subscribe_to_bus(bus)

    MEMORY_PATH.mkdir(parents=True, exist_ok=True)
    smfs = SiliconMemoryFS(base_path=str(MEMORY_PATH))
    smfs.initialize()

    registry = ModuleRegistry()
    neural_api = NeuralAPI()
    # O driver simulado precisa ter os mesmos canais do artefato ativo; senão
    # a NeuralAPI não consegue mapear a janela e o EA nunca calibra.
    model_channels = neural_api.onnx_model.channels if neural_api.onnx_model else None
    bci = SimulatedBCIDriver(n_channels=len(model_channels) if model_channels else 8)
    bci.connect()

    return System(
        kernel=kernel,
        firewall=NeuralFirewall(),
        bus=bus,
        smfs=smfs,
        identity=IdentityManager(),
        registry=registry,
        marketplace=MarketplaceManager(registry=registry, sandbox_handler=None),
        language=language,
        neural_api=neural_api,
        bci=bci,
    )


def _internal(obj: object, name: str, default: Any) -> Any:
    """Lê atributos internos do pacote ``nios`` em um único lugar.

    Idealmente o pacote exporia propriedades públicas (``smfs.is_initialized``,
    ``bci.is_connected``, ``bus.subscriber_counts`` ...). Até lá, centralizar o
    acesso evita espalhar ``_atributos`` pelo painel e impede ``AttributeError``.
    """
    return getattr(obj, name, default)


def smfs_ready(s: System) -> bool:
    return bool(_internal(s.smfs, "_initialized", False))


def bci_connected(s: System) -> bool:
    return bool(_internal(s.bci, "_connected", False))


def language_mode(s: System) -> str:
    """Modo do módulo de linguagem: SLM ONNX ou o fallback por regras."""
    return "SLM ONNX" if s.language.is_loaded else "fallback por regras"


def ea_window(s: System, api: NeuralAPI) -> Any:
    """Janela ``(canais, amostras)`` para recalibrar o EA do artefato v2.

    Usa a última janela completa decodificada. Sem janela, lê
    ``EA_CALIBRATION_SECONDS`` do driver BCI conectado. Sem driver, devolve ``None``.
    """
    window = api.alignment_window()
    if window is not None:
        return window
    model = api.onnx_model
    if model is None or not bci_connected(s):
        return None
    mapper = _internal(api, "_model_frame", None)
    if mapper is None:
        return None
    needed = max(int(EA_CALIBRATION_SECONDS * float(model.sampling_rate)), EA_MIN_SAMPLES)
    try:
        frames = [mapper(s.bci.read_signal(), model) for _ in range(needed)]
    except Exception:
        logger.exception("Falha ao ler sinal para o EA")
        return None
    if any(frame is None for frame in frames):
        return None
    return np.asarray(frames, dtype=float).T


def capture_trial_window(s: System, api: NeuralAPI, trial_seconds: float) -> Any:
    """Janela ``(canais, amostras)`` de um trial da calibração guiada."""
    window = api.alignment_window()
    if window is not None:
        return np.asarray(window, dtype=float)
    if not bci_connected(s):
        return None
    channels = int(s.bci.get_channel_count())
    rate = float(s.bci.get_sample_rate())
    if channels <= 0 or rate <= 0 or trial_seconds <= 0:
        return None
    samples = max(int(float(trial_seconds) * rate), EA_MIN_SAMPLES)
    try:
        frames = [
            np.asarray(s.bci.read_signal().channels, dtype=float)
            for _ in range(samples)
        ]
    except Exception:
        logger.exception("Falha ao ler sinal para a captura trial a trial")
        return None
    array = np.asarray(frames, dtype=float)
    if array.ndim != 2 or array.shape[1] != channels or array.size == 0:  # noqa: PLR2004
        return None
    return array.T


def calibration_protocol() -> GuidedCalibrationProtocol:
    protocol = st.session_state.get(GUIDED_PROTOCOL_KEY)
    if not isinstance(protocol, GuidedCalibrationProtocol):
        protocol = GuidedCalibrationProtocol(trials_per_class=5, seed=0)
        st.session_state[GUIDED_PROTOCOL_KEY] = protocol
    return protocol


def load_confidence_report(path: Any) -> dict[str, Any]:
    """Carrega e valida um relatório JSON de calibração/confiança."""
    target = Path(str(path))
    if not target.is_file():
        msg = f"arquivo não encontrado: {target}"
        raise FileNotFoundError(msg)
    report = json.loads(target.read_text(encoding="utf-8"))
    if not isinstance(report, dict) or report.get("schema") != "nios-calibration-report":
        msg = "schema inválido (esperado nios-calibration-report)"
        raise ValueError(msg)
    required = ("dataset", "cohort", "n", "ece", "brier", "calibrator", "risk_coverage")
    missing = [key for key in required if key not in report]
    if missing:
        msg = f"campos obrigatórios ausentes: {', '.join(missing)}"
        raise ValueError(msg)
    calibrator = report.get("calibrator")
    if not isinstance(calibrator, dict) or "temperature" not in calibrator:
        msg = "calibrador sem temperatura"
        raise ValueError(msg)
    return report


def render_guided_capture(s: System, api: NeuralAPI) -> None:
    """Captura trial a trial usando o histórico do protocolo guiado."""
    st.subheader("🧪 Captura trial a trial")
    st.caption(
        "Cada tentativa aceita ou rejeitada entra no histórico do protocolo. "
        "A tentativa rejeitada repete o mesmo cue."
    )
    protocol = calibration_protocol()
    summary = protocol.summary()
    cue = summary["current_label"] or "—"
    st.write(
        f"**Progresso:** {summary['collected']}/{summary['planned']} trials · "
        f"**Rejeitados:** {summary['rejected']} · **Cue atual:** `{cue}`"
    )
    if protocol.is_complete:
        st.info("Protocolo completo. Calibre o decodificador com os trials coletados.")
        fit_col, reset_col = st.columns(2)
        if fit_col.button("✅ Calibrar com o protocolo", key="guided_fit", **STRETCH):
            def fit() -> None:
                result = calibrate_from_protocol(api, protocol)
                if not result.success:
                    raise ValueError(result.message)

            if run_action("Calibrar com protocolo", fit, "Calibração guiada concluída"):
                st.rerun()
        if reset_col.button("🔁 Novo protocolo", key="guided_reset", **STRETCH):
            protocol.reset()
            st.rerun()
    else:
        accept_col, reject_col = st.columns(2)
        if accept_col.button("✅ Capturar trial", key="guided_accept", **STRETCH):
            window = capture_trial_window(s, api, protocol.trial_seconds)
            if window is None:
                st.warning("Sem janela de sinal. Conecte o BCI e tente de novo.")
            else:
                try:
                    protocol.add_trial(window)
                except ValueError as exc:
                    st.warning(str(exc))
                else:
                    st.rerun()
        if reject_col.button("⏭️ Rejeitar trial", key="guided_reject", **STRETCH):
            try:
                protocol.add_trial(None, accepted=False)
            except ValueError as exc:
                st.warning(str(exc))
            else:
                st.rerun()
    history = protocol.history()
    if history:
        st.dataframe(history)


def render_confidence_panel() -> None:
    """Mostra o relatório de confiança com proveniência e temperatura."""
    st.subheader("📊 Calibração e confiança")
    st.caption(
        "Toda métrica declara dataset, coorte e N. O calibrador é ajustado só em "
        "calibration/validation, nunca no conjunto de teste."
    )
    path = st.text_input(
        "Relatório de calibração (JSON)",
        value=str(DEFAULT_CALIBRATION_REPORT),
        key="calibration_report_path",
    ).strip()
    if st.button("Carregar relatório", key="load_calibration_report", **STRETCH):
        try:
            report = load_confidence_report(path)
        except Exception as exc:
            st.error(f"Relatório de calibração: {exc}")
        else:
            st.session_state[CALIBRATION_REPORT_KEY] = report
    report = st.session_state.get(CALIBRATION_REPORT_KEY)
    if not isinstance(report, dict):
        st.info("Nenhum relatório carregado. Gere um com evaluate_calibrator e carregue o JSON.")
        return
    dataset = str(report["dataset"])
    cohort = str(report["cohort"])
    n_total = int(report["n"])
    st.write(f"**Dataset:** `{dataset}` · **Coorte:** `{cohort}` · **N:** {n_total}")
    calibrator = report["calibrator"]
    temperature = float(calibrator["temperature"])
    ece = float(report["ece"])
    brier = float(report["brier"])
    accuracy = report.get("accuracy")
    metrics = st.columns(4)
    metrics[0].metric("Temperatura", f"{temperature:.2f}")
    metrics[1].metric("ECE", f"{ece:.3f}")
    metrics[2].metric("Brier", f"{brier:.3f}")
    metrics[3].metric(
        "Acurácia", f"{float(accuracy):.3f}" if accuracy is not None else "—"
    )
    fit_split = str(calibrator.get("fit_split", "—"))
    fit_n = calibrator.get("fit_n", "—")
    st.caption(
        f"Calibrador ajustado em {fit_split} (N={fit_n}) · temperatura {temperature:.2f} · "
        f"ECE antes {float(report.get('ece_before', ece)):.3f} · "
        f"Brier antes {float(report.get('brier_before', brier)):.3f}"
    )
    warning = str(report.get("warning") or "")
    if report.get("small_sample"):
        st.warning(warning or "Amostra pequena: use o intervalo de incerteza.")
    uncertainty = report.get("uncertainty")
    if isinstance(uncertainty, dict):
        wilson = uncertainty.get("accuracy_wilson_95ci")
        if isinstance(wilson, list) and len(wilson) == 2:  # noqa: PLR2004
            st.write(
                f"**Acurácia (IC Wilson 95%):** {float(wilson[0]):.3f}–{float(wilson[1]):.3f}"
            )
    risk_rows = report.get("risk_coverage")
    if isinstance(risk_rows, list) and risk_rows:
        st.markdown("**Cobertura x risco**")
        st.dataframe(risk_rows)


def memory_entries(s: System) -> list[Any]:
    return list(_internal(s.smfs, "_memories", {}).values())


def bus_subscriber_counts(s: System) -> dict[str, int]:
    subs = _internal(s.bus, "_subscribers", {})
    return {domain.value: len(handlers) for domain, handlers in subs.items()}


def component_health(s: System) -> list[tuple[str, bool, str]]:
    """Fonte única de saúde dos componentes (sidebar e visão geral).

    Apenas Kernel, Memória, Language e BCI têm verificação real. Os demais
    ainda não expõem health-check e aparecem como online por estarem instanciados.
    """
    return [
        ("Kernel Cognitivo", bool(s.kernel.is_running), "Roteamento cognitivo ativo"),
        ("Neural Firewall", True, "Políticas de segurança carregadas"),
        ("Cognitive Bus", True, "Comunicação semântica operacional"),
        ("Silicon Memory FS", smfs_ready(s), "Sistema de arquivos de silício"),
        ("Identity Manager", True, "Gerenciador de identidade carregado"),
        ("Marketplace", True, "Catálogo de módulos disponível"),
        ("Language Module", True, f"Módulo de linguagem ({language_mode(s)})"),
        ("Neural API", True, "Camada de tradução neural"),
        ("BCI Driver (Simulado)", bci_connected(s), "Driver de interface neural"),
    ]


# ---------------------------------------------------------------------------
# Estado de sessão, alertas e utilitários de UI
# ---------------------------------------------------------------------------
def init_session_state() -> None:
    for key, value in {"packet_history": [], "alerts": [], "pending_toasts": []}.items():
        st.session_state.setdefault(key, value)


def add_alert(level: str, message: str) -> None:
    """Registra um alerta e agenda um toast para a próxima renderização."""
    entry = {"level": level, "message": message, "time": datetime.now().strftime("%H:%M:%S")}
    st.session_state.alerts = [*st.session_state.alerts, entry][-MAX_ALERTS:]
    st.session_state.pending_toasts = [*st.session_state.pending_toasts, entry]


def flush_toasts() -> None:
    for entry in st.session_state.pending_toasts:
        st.toast(entry["message"], icon=ALERT_ICONS.get(entry["level"], "ℹ️"))
    st.session_state.pending_toasts = []


def run_action(label: str, fn: Callable[[], Any], success: str | None = None) -> bool:
    """Executa uma ação do usuário sem derrubar a página em caso de erro."""
    try:
        fn()
    except Exception as exc:
        logger.exception("Falha em '%s'", label)
        st.error(f"{label}: {exc}")
        return False
    if success:
        add_alert("SUCCESS", success)
    return True


def confirm_button(label: str, key: str, container: Any = None) -> bool:
    """Botão em duas etapas para ações destrutivas. Retorna True quando confirmado."""
    ui = st if container is None else container
    flag = f"confirm_{key}"
    if not st.session_state.get(flag):
        if ui.button(label, key=key, **STRETCH):
            st.session_state[flag] = True
            st.rerun()
        return False
    ui.warning("Confirmar esta ação?")
    yes_col, no_col = ui.columns(2)
    if yes_col.button("Sim", key=f"{key}_yes", **STRETCH):
        st.session_state[flag] = False
        return True
    if no_col.button("Cancelar", key=f"{key}_no", **STRETCH):
        st.session_state[flag] = False
        st.rerun()
    return False


def select_enum(label: str, enum_cls: Any, key: str) -> Any:
    return st.selectbox(label, options=list(enum_cls), format_func=lambda e: e.value, key=key)


def accepts_field(cls: type, name: str) -> bool:
    """True se a dataclass/modelo pydantic ``cls`` possui o campo ``name``."""
    if is_dataclass(cls):
        return name in {f.name for f in fields(cls)}
    model_fields = getattr(cls, "model_fields", None)
    return bool(model_fields) and name in model_fields


def record_packet_event(packet: CognitivePacket, decision: Any, authorized: bool) -> None:
    history = st.session_state.packet_history
    history.append(
        {
            "timestamp": datetime.now().strftime("%H:%M:%S.%f")[:-3],
            "packet_id": str(packet.packet_id)[:8],
            "domain": packet.domain.value,
            "intent": packet.intent,
            "consent": packet.consent_level.value,
            "confidence": packet.confidence,
            "priority": packet.priority,
            "target": decision.target.value if decision else "N/A",
            "reason": decision.reason if decision else "N/A",
            "latency_ms": round(decision.estimated_latency_ms, 2) if decision else 0,
            "authorized": authorized,
        }
    )
    st.session_state.packet_history = history[-MAX_PACKET_HISTORY:]


def render_packet_table(limit: int) -> None:
    history = st.session_state.packet_history
    if not history:
        st.info("Nenhum pacote processado ainda.")
        return
    rows = [
        {label: pkt[key] for key, label in PACKET_COLUMNS.items()}
        for pkt in reversed(history[-limit:])
    ]
    st.dataframe(rows, hide_index=True, **STRETCH)


def render_health_card(name: str, ok: bool, description: str) -> None:
    css = "online" if ok else "offline"
    status = "🟢 ONLINE" if ok else "🔴 OFFLINE"
    st.markdown(
        f"<div class='control-card'><strong>{html.escape(name)}</strong><br>"
        f"<span class='status-{css}'>{status}</span><br>"
        f"<small>{html.escape(description)}</small></div>",
        unsafe_allow_html=True,
    )


def restart_kernel(s: System) -> None:
    s.kernel.stop()
    s.kernel.start()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
def render_sidebar(s: System, pages: list[str]) -> str:
    st.sidebar.title("🎛️ NIOS v2.0")
    st.sidebar.caption(f"Painel de Controle · v{APP_VERSION}")
    st.sidebar.divider()

    st.sidebar.subheader("📊 Status dos Componentes")
    for name, ok, _ in component_health(s):
        st.sidebar.markdown(f"{'🟢' if ok else '🔴'} {name}")
    st.sidebar.divider()

    st.sidebar.subheader("🧭 Navegação")
    page = st.sidebar.radio("Seção", pages, key="nav_page")
    st.sidebar.divider()

    st.sidebar.subheader("🚀 Ações Rápidas")
    if st.sidebar.button("🔄 Reiniciar Kernel", key="sb_restart", **STRETCH):
        if run_action("Reiniciar kernel", lambda: restart_kernel(s), "Kernel reiniciado"):
            st.rerun()
    if st.sidebar.button("🧹 Limpar Histórico de Pacotes", key="sb_clear_packets", **STRETCH):
        st.session_state.packet_history = []
        add_alert("INFO", "Histórico de pacotes limpo")
        st.rerun()
    if confirm_button("🗑️ Limpar Log de Auditoria", key="sb_clear_audit", container=st.sidebar):
        if run_action("Limpar auditoria", s.firewall.clear_audit_log, "Log de auditoria limpo"):
            st.rerun()
    st.sidebar.divider()

    st.sidebar.subheader("⚙️ Atualização Automática")
    auto = st.sidebar.checkbox("Ativar (Visão Geral e Driver BCI)", key="auto_refresh")
    st.sidebar.slider(
        "Intervalo (s)", 0.5, 10.0, 2.0, 0.5, key="refresh_interval", disabled=not auto
    )
    st.sidebar.divider()

    with st.sidebar.expander("🔔 Alertas recentes"):
        alerts = st.session_state.alerts[-10:]
        if not alerts:
            st.caption("Sem alertas.")
        for alert in reversed(alerts):
            icon = ALERT_ICONS.get(alert["level"], "ℹ️")
            st.caption(f"{alert['time']} {icon} {alert['message']}")
    return str(page)


# ---------------------------------------------------------------------------
# Páginas
# ---------------------------------------------------------------------------
def page_overview(s: System) -> None:
    st.title("📈 Visão Geral do Sistema")
    st.markdown("Monitoramento dos componentes do NIOS v2.0")

    km = s.kernel.metrics
    fm = s.firewall.metrics
    cols = st.columns(5)
    cols[0].metric("Pacotes Roteados", km.total_packets_routed)
    cols[1].metric("Permitidos (Firewall)", fm["allowed"])
    cols[2].metric("Bloqueados (Firewall)", fm["blocked"])
    cols[3].metric("Latência Média (ms)", round(km.average_latency_ms, 2))
    cols[4].metric("Rotas Privacidade", km.privacy_preserving_routes)

    st.divider()
    st.subheader("🏥 Saúde dos Componentes")
    grid = st.columns(3)
    for i, (name, ok, desc) in enumerate(component_health(s)):
        with grid[i % 3]:
            render_health_card(name, ok, desc)

    st.divider()
    st.subheader("📜 Atividade Recente")
    render_packet_table(10)


def page_kernel(s: System) -> None:
    st.title("⚡ Kernel Cognitivo - Controle de Roteamento")
    st.markdown("Gerencie o escalonador cognitivo e acompanhe o roteamento por alvo.")

    metrics = s.kernel.metrics
    running = bool(s.kernel.is_running)
    by_target = metrics.routing_by_target
    target_rows = [{"Alvo": t.value, "Pacotes": by_target.get(t, 0)} for t in ExecutionTarget]

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🎛️ Controles do Kernel")
        if st.button("▶️ Iniciar Kernel", key="k_start", disabled=running, **STRETCH):
            if run_action("Iniciar kernel", s.kernel.start, "Kernel iniciado"):
                st.rerun()
        if st.button("⏹️ Parar Kernel", key="k_stop", disabled=not running, **STRETCH):
            if run_action("Parar kernel", s.kernel.stop, "Kernel parado"):
                st.rerun()
        if st.button("🔄 Reiniciar Kernel", key="k_restart", **STRETCH):
            if run_action("Reiniciar kernel", lambda: restart_kernel(s), "Kernel reiniciado"):
                st.rerun()

        st.divider()
        st.write("**Pacotes por alvo de execução**")
        st.dataframe(target_rows, hide_index=True, **STRETCH)

    with col2:
        st.subheader("📊 Métricas do Kernel")
        st.write(f"**Status:** {'Executando' if running else 'Parado'}")
        st.write(f"**Total de pacotes:** {metrics.total_packets_routed}")
        st.write(f"**Latência média:** {metrics.average_latency_ms:.2f} ms")
        st.write(f"**Rotas preservando privacidade:** {metrics.privacy_preserving_routes}")
        samples = len(_internal(s.kernel, "_latency_samples", ()))
        st.write(f"**Amostras de latência:** {samples}")

        st.divider()
        st.subheader("Distribuição por Alvo")
        if any(row["Pacotes"] for row in target_rows):
            st.bar_chart(target_rows, x="Alvo", y="Pacotes", height=300)
        else:
            st.info("Nenhum pacote roteado ainda.")


def page_firewall(s: System) -> None:
    st.title("🔒 Neural Firewall - Controle de Segurança")
    st.markdown("Gerencie políticas, teste o sandbox e consulte a auditoria.")

    tab_pol, tab_sandbox, tab_audit, tab_cfg = st.tabs(
        ["Políticas", "Sandbox & Rate Limit", "Auditoria", "Configurações"]
    )

    with tab_pol:
        st.subheader("📋 Adicionar Política")
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            pol_domain = select_enum("Domínio", CognitiveDomain, "pol_domain")
        with c2:
            pol_intent = st.text_input("Intenção", value="write", key="pol_intent")
        with c3:
            pol_rule = st.selectbox(
                "Regra",
                options=[FirewallRule.ALLOW, FirewallRule.BLOCK, FirewallRule.SANDBOX],
                format_func=lambda r: r.value,
                key="pol_rule",
            )
        with c4:
            pol_consent = select_enum("Consentimento Mínimo", ConsentLevel, "pol_consent")

        if st.button("+ Adicionar Política", key="pol_add", **STRETCH):
            intent = pol_intent.strip()
            if not intent:
                st.warning("Informe a intenção da política.")
            else:
                policy = FirewallPolicy(
                    domain=pol_domain, intent=intent, rule=pol_rule, min_consent=pol_consent
                )
                ok = run_action(
                    "Adicionar política",
                    lambda: s.firewall.add_policy(policy),
                    f"Política adicionada: {pol_domain.value}/{intent}",
                )
                if ok:
                    st.rerun()

        st.divider()
        st.subheader("Contadores do Firewall")
        fm = s.firewall.metrics
        m1, m2, m3 = st.columns(3)
        m1.metric("Permitidos", fm["allowed"])
        m2.metric("Bloqueados", fm["blocked"])
        m3.metric("Sandboxed", fm["sandboxed"])
        st.caption("A listagem das políticas ativas depende de uma API pública no NeuralFirewall.")

    with tab_sandbox:
        st.subheader("🛡️ Teste de Sandbox")
        st.caption(
            "O teste passa pelo firewall de verdade: ele altera os contadores, "
            "a auditoria e o rate limit."
        )
        if st.button("🧪 Testar Sandbox", key="fw_sandbox_test", **STRETCH):
            test_pkt = CognitivePacket(
                intent="test_sandbox",
                confidence=0.5,
                priority=5,
                consent_level=ConsentLevel.READ_ONLY,
                domain=CognitiveDomain.MEMORY,
                source="firewall_test",
            )
            try:
                allowed = bool(s.firewall.authorize_stimulation(test_pkt))
            except Exception as exc:
                logger.exception("Falha no teste de sandbox")
                st.error(f"Teste de sandbox: {exc}")
            else:
                (st.success if allowed else st.warning)(
                    "✅ Permitido" if allowed else "❌ Bloqueado"
                )
                add_alert("INFO", f"Teste de sandbox: {'permitido' if allowed else 'bloqueado'}")

    with tab_audit:
        st.subheader("📜 Log de Auditoria")
        entries = s.firewall.get_audit_log()
        if not entries:
            st.info("Nenhum evento de auditoria registrado.")
        else:
            rows = [
                {
                    "Hora": datetime.fromtimestamp(e.timestamp).strftime("%H:%M:%S"),
                    "Domínio": e.domain.value,
                    "Intenção": e.intent,
                    "Consentimento": e.consent_level.value,
                    "Permitido": "✅" if e.allowed else "❌",
                    "Razão": e.reason,
                    "Risco": f"{e.risk_score:.2f}",
                }
                for e in entries[-50:]
            ]
            st.dataframe(rows, hide_index=True, **STRETCH)
            left, right = st.columns(2)
            with left:
                if confirm_button("🗑️ Limpar Log de Auditoria", key="fw_clear_audit"):
                    if run_action(
                        "Limpar auditoria", s.firewall.clear_audit_log, "Auditoria limpa"
                    ):
                        st.rerun()
            with right:
                intact = s.firewall.verify_audit_integrity()
                st.write(f"**Integridade:** {'✅ Válida' if intact else '❌ Comprometida'}")

    with tab_cfg:
        st.subheader("⚙️ Parâmetros de referência")
        st.caption("Valores documentados do projeto, não lidos do firewall em tempo real.")
        st.write("**Consentimento padrão:** FULL")
        st.write("**Rate limiting:** 2 requisições por minuto por domínio/intenção")
        st.write("**Verificação de expiração:** ativa")
        st.write("**Hash chain de auditoria:** ativa (SHA-256)")


def page_bus(s: System) -> None:
    st.title("🚌 Cognitive Bus - Comunicação Semântica")
    st.markdown("Gerencie assinaturas, publique mensagens e consulte o histórico.")

    counts = bus_subscriber_counts(s)
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("📡 Assinaturas por Domínio")
        if counts:
            rows = [{"Domínio": d, "Assinantes": n} for d, n in counts.items()]
            st.bar_chart(rows, x="Domínio", y="Assinantes", height=300)
        else:
            st.info("Nenhuma assinatura ativa.")

        st.divider()
        st.subheader("Publicar Mensagem")
        pub_domain = select_enum("Domínio", CognitiveDomain, "bus_pub_domain")
        pub_intent = st.text_input("Intenção", value="broadcast", key="bus_pub_intent")
        pub_content = st.text_area("Conteúdo", value="Mensagem de teste", key="bus_pub_content")

        if st.button("📤 Publicar", key="bus_publish", **STRETCH):
            if not pub_intent.strip():
                st.warning("Informe a intenção da mensagem.")
            else:
                pkt = CognitivePacket(
                    intent=pub_intent.strip(),
                    confidence=1.0,
                    priority=5,
                    consent_level=ConsentLevel.FULL,
                    domain=pub_domain,
                    source="bus_control_panel",
                    metadata={"content": pub_content},
                )
                if run_action(
                    "Publicar mensagem",
                    lambda: s.bus.publish(pkt),
                    f"Mensagem publicada em {pub_domain.value}",
                ):
                    st.rerun()

    with col2:
        st.subheader("📜 Histórico por Domínio")
        history_rows = []
        for domain in CognitiveDomain:
            recent = s.bus.get_recent_history(domain, limit=50)
            if recent:
                history_rows.append({"Domínio": domain.value, "Mensagens": len(recent)})
        if history_rows:
            st.bar_chart(history_rows, x="Domínio", y="Mensagens", height=300)
        else:
            st.info("Nenhum pacote no histórico.")

        st.divider()
        st.subheader("Assinantes Ativos")
        if counts:
            st.dataframe(
                [{"Domínio": d, "Assinantes": n} for d, n in counts.items()],
                hide_index=True,
                **STRETCH,
            )
        else:
            st.caption("Nenhum assinante registrado.")


def store_memory(
    s: System,
    user_id: str,
    domain: Any,
    source: Any,
    content: str,
    encrypted: bool,
    tags: list[str],
) -> None:
    kwargs: dict[str, Any] = {
        "user_id": user_id,
        "domain": domain.value,
        "content": content,
        "source": source.value,
        "encrypted": encrypted,
    }
    if tags and accepts_field(MemoryEntry, "tags"):
        kwargs["tags"] = tags
    s.smfs.store(MemoryEntry(**kwargs))


def page_memory(s: System) -> None:
    st.title("💾 Silicon Memory FS - Gerenciamento de Memória")
    st.markdown("Armazene, recupere e busque memórias no sistema de arquivos de silício.")

    tab_store, tab_get, tab_stats = st.tabs(["Armazenar", "Recuperar", "Estatísticas"])

    with tab_store:
        st.subheader("💾 Armazenar Nova Memória")
        col1, col2 = st.columns(2)
        with col1:
            user = st.text_input("ID do Usuário", value="user_001", key="mem_user")
            domain = select_enum("Domínio", CognitiveDomain, "mem_domain")
            source = select_enum("Fonte", MemorySource, "mem_source")
        with col2:
            content = st.text_area("Conteúdo", value="Memória de exemplo", key="mem_content")
            encrypted = st.checkbox("Criptografar", value=False, key="mem_encrypted")
            raw_tags = st.text_input("Tags (vírgula)", value="exemplo,teste", key="mem_tags")
            if not accepts_field(MemoryEntry, "tags"):
                st.caption("O modelo MemoryEntry atual não possui o campo 'tags'; serão ignoradas.")

        if st.button("💾 Salvar Memória", key="mem_save", **STRETCH):
            tags = [t.strip() for t in raw_tags.split(",") if t.strip()]
            if not user.strip() or not content.strip():
                st.warning("Informe o usuário e o conteúdo da memória.")
            elif run_action(
                "Salvar memória",
                lambda: store_memory(s, user.strip(), domain, source, content, encrypted, tags),
                f"Memória salva para {user.strip()}",
            ):
                st.rerun()

    with tab_get:
        st.subheader("🔍 Recuperar Memória")
        ret_user = st.text_input("ID do Usuário", value="user_001", key="ret_user")
        ret_domain = st.selectbox(
            "Domínio (opcional)",
            options=[None, *CognitiveDomain],
            format_func=lambda d: "Todos" if d is None else d.value,
            key="ret_domain",
        )
        ret_limit = st.number_input("Limite", min_value=1, max_value=100, value=10, key="ret_limit")
        ret_search = st.text_input("Filtrar por texto", value="", key="ret_search")

        if st.button("🔍 Buscar Memórias", key="mem_search", **STRETCH):
            try:
                results = s.smfs.retrieve(
                    user_id=ret_user.strip(),
                    domain=ret_domain.value if ret_domain is not None else None,
                    limit=int(ret_limit),
                )
            except Exception as exc:
                logger.exception("Falha ao recuperar memórias")
                st.error(f"Buscar memórias: {exc}")
            else:
                needle = ret_search.strip().lower()
                if needle:
                    results = [r for r in results if needle in str(r.content).lower()]
                if results:
                    st.dataframe(
                        [
                            {"Domínio": r.domain, "Fonte": r.source, "Conteúdo": r.content}
                            for r in results
                        ],
                        hide_index=True,
                        **STRETCH,
                    )
                else:
                    st.info("Nenhuma memória encontrada.")

    with tab_stats:
        st.subheader("📊 Estatísticas da Memória")
        entries = memory_entries(s)
        c1, c2, c3 = st.columns(3)
        c1.metric("Total de Memórias", len(entries))
        c2.metric("Usuários", len({e.user_id for e in entries}))
        c3.metric("Criptografadas", sum(1 for e in entries if e.encrypted))


def page_identity(s: System) -> None:
    st.title("👤 Identity Manager - Gerenciamento de Identidade")
    st.markdown("Registre usuários e memórias de identidade.")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📝 Registrar Usuário")
        user_id = st.text_input("ID do Usuário", value="user_new", key="id_user")
        name = st.text_input("Nome", value="Novo Usuário", key="id_name")
        if st.button("👤 Registrar", key="id_register", **STRETCH):
            if not user_id.strip() or not name.strip():
                st.warning("Informe o ID e o nome do usuário.")
            elif run_action(
                "Registrar usuário",
                lambda: s.identity.register_user(
                    user_id.strip(), {"name": name.strip()}
                ),
                f"Usuário {user_id.strip()} registrado",
            ):
                st.rerun()

    with col2:
        st.subheader("🧠 Registrar Memória")
        mem_user = st.text_input("ID do Usuário", value="user_001", key="mem_user_id")
        mem_content = st.text_area("Conteúdo", value="Memória de identidade", key="mem_content_id")
        mem_source = select_enum("Fonte", MemorySource, "mem_source_type")
        if st.button("🧠 Registrar Memória", key="id_register_memory", **STRETCH):
            if not mem_user.strip() or not mem_content.strip():
                st.warning("Informe o usuário e o conteúdo.")
            elif run_action(
                "Registrar memória",
                lambda: s.identity.register_memory(
                    MemoryRegistration(
                        entry_id=str(uuid4()),
                        user_id=mem_user.strip(),
                        domain=CognitiveDomain.IDENTITY,
                        source=mem_source,
                        content=mem_content,
                    )
                ),
                f"Memória registrada para {mem_user.strip()}",
            ):
                st.rerun()

    st.divider()
    st.subheader("📊 Estatísticas de Identidade")
    users = _internal(s.identity, "_users", {})
    records = _internal(s.identity, "_memories", {})
    c1, c2 = st.columns(2)
    c1.metric("Usuários registrados", len(users))
    c2.metric("Memórias registradas", len(records))


def build_module(
    name: str, version: str, domain: Any, author: str, description: str, sandbox: bool, consent: Any
) -> CognitiveModule:
    # Atenção: este hash identifica os metadados, não o código do módulo.
    checksum = hashlib.sha256(f"{name}{version}{author}".encode()).hexdigest()
    return CognitiveModule(
        name=name,
        version=version,
        domain=domain,
        author=author,
        description=description,
        checksum=checksum,
        requires_sandbox=sandbox,
        min_consent=consent,
    )


def page_marketplace(s: System) -> None:
    st.title("🏪 Marketplace Cognitivo - Módulos")
    st.markdown("Instale e remova módulos cognitivos.")

    tab_catalog, tab_install = st.tabs(["Catálogo", "Instalar Novo"])

    with tab_catalog:
        st.subheader("📦 Módulos Registrados")
        modules = s.registry.list_modules()
        if not modules:
            st.info("Nenhum módulo registrado.")
        for mod in modules:
            col1, col2, col3 = st.columns([3, 1, 1])
            with col1:
                st.write(f"**{mod.name}** v{mod.version}")
                st.caption(f"Domínio: {mod.domain.value} | Autor: {mod.author}")
            with col2:
                st.write("🟢 Ativo" if mod.enabled else "🔴 Inativo")
            with col3:
                if confirm_button("🗑️ Remover", key=f"remove_{mod.name}", container=col3):
                    if run_action(
                        "Remover módulo",
                        lambda m=mod: s.registry.remove_module(m.name),
                        f"Módulo {mod.name} removido",
                    ):
                        st.rerun()

    with tab_install:
        st.subheader("+ Instalar Novo Módulo")
        col1, col2 = st.columns(2)
        with col1:
            name = st.text_input("Nome", value="novo_modulo", key="new_mod_name").strip()
            version = st.text_input("Versão", value="1.0.0", key="new_mod_version").strip()
            domain = select_enum("Domínio", CognitiveDomain, "new_mod_domain")
        with col2:
            author = st.text_input("Autor", value="NIOS Control Panel", key="new_mod_author")
            sandbox = st.checkbox("Requer Sandbox", value=False, key="new_mod_sandbox")
            consent = select_enum("Consentimento Mínimo", ConsentLevel, "new_mod_consent")
        desc = st.text_area("Descrição", value="Módulo cognitivo personalizado", key="new_mod_desc")

        if st.button("📦 Instalar Módulo", key="mod_install", **STRETCH):
            existing = {m.name for m in s.registry.list_modules()}
            if not MODULE_NAME_RE.match(name):
                st.warning("Nome inválido: use 2 a 64 letras, números, '_' ou '-'.")
            elif not VERSION_RE.match(version):
                st.warning("Versão inválida: use o formato 1.0.0.")
            elif name in existing:
                st.warning(f"Já existe um módulo chamado '{name}'.")
            else:
                module = build_module(name, version, domain, author.strip(), desc, sandbox, consent)
                if run_action(
                    "Instalar módulo",
                    lambda: s.registry.register_module(module),
                    f"Módulo {name} instalado",
                ):
                    st.rerun()


def render_channel_band_diagnostic(diagnostic: dict[str, Any] | None) -> None:
    """Renderiza o diagnóstico descritivo canal/banda em SVG leve."""
    from nios.channel_diagnostics import DIAGNOSTIC_WARNING  # noqa: PLC0415

    if not isinstance(diagnostic, dict):
        st.caption("Sem diagnóstico canal/banda.")
        return
    warning = str(diagnostic.get("warning") or DIAGNOSTIC_WARNING)
    if not diagnostic.get("available"):
        reason = str(diagnostic.get("reason") or "unavailable")
        st.warning(f"Diagnóstico canal/banda indisponível · motivo: `{reason}`")
        st.caption(warning)
        return
    channels = diagnostic.get("channels")
    if not isinstance(channels, list) or not channels:
        st.warning("Diagnóstico canal/banda sem canais.")
        st.caption(warning)
        return
    band_names = ("theta", "alpha", "beta")
    band_colors = {"theta": "#4c78a8", "alpha": "#f58518", "beta": "#54a24b"}
    row_height = 92
    width = 640
    height = 28 + row_height * len(channels)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" '
        f'height="{height}" viewBox="0 0 {width} {height}" '
        'role="img" aria-label="Diagnóstico descritivo canal/banda" '
        'style="background:#ffffff;border:1px solid #d9d9d9">'
    ]
    for index, item in enumerate(channels):
        name = html.escape(str(item.get("channel", f"ch{index}")))
        power = item.get("relative_band_power")
        power_dict = power if isinstance(power, dict) else {}
        variance = float(item.get("normalized_variance", 0.0) or 0.0)
        y = 24 + index * row_height
        parts.append(
            f'<text x="12" y="{y}" font-size="14" font-weight="bold">{name}</text>'
        )
        for band_index, band in enumerate(band_names):
            value = float(power_dict.get(band, 0.0) or 0.0)
            value = min(max(value, 0.0), 1.0)
            bar_width = round(value * 360, 2)
            bar_y = y + 12 + band_index * 18
            parts.append(
                f'<text x="12" y="{bar_y + 12}" font-size="11">{band}</text>'
                f'<rect x="64" y="{bar_y}" width="{bar_width}" height="12" '
                f'fill="{band_colors[band]}" aria-label="{name} {band} '
                f'{value:.2f}"></rect>'
                f'<text x="{64 + bar_width + 6}" y="{bar_y + 11}" '
                f'font-size="11">{value:.2f}</text>'
            )
        var_width = round(min(max(variance, 0.0), 1.0) * 360, 2)
        parts.append(
            f'<text x="440" y="{y + 12}" font-size="11">variância</text>'
            f'<rect x="500" y="{y}" width="{var_width}" height="12" '
            f'fill="#7f7f7f" aria-label="{name} variância {variance:.2f}"></rect>'
        )
    parts.append("</svg>")
    st.markdown("".join(parts), unsafe_allow_html=True)
    st.caption(warning)


def render_decision_explanation(
    explanation: dict[str, Any] | None,
    *,
    empty_message: str = "Sem abstenção ou bloqueio na última decisão.",
) -> None:
    """Mostra motivo, gate, método e detalhes da última abstenção/bloqueio."""
    from nios.explainability import EXPLANATION_METHOD  # noqa: PLC0415

    if not isinstance(explanation, dict):
        st.caption(empty_message)
        return
    decision = str(explanation.get("decision", ""))
    reason = str(explanation.get("reason", ""))
    gate = str(explanation.get("gate", ""))
    st.warning(f"**{decision}** · motivo: `{reason}` · gate: `{gate}`")
    st.caption(
        f"Método declarado: {explanation.get('method', EXPLANATION_METHOD)}"
    )
    details = explanation.get("details")
    if isinstance(details, dict) and details:
        detail_rows = [
            {
                "campo": key,
                "valor": json.dumps(value, ensure_ascii=False)
                if isinstance(value, (dict, list))
                else value,
            }
            for key, value in details.items()
        ]
        st.dataframe(detail_rows, hide_index=True)
    attribution = explanation.get("diagnostic_attribution")
    if isinstance(attribution, dict):
        render_channel_band_diagnostic(attribution)
    with st.expander("Explicação (JSON)"):
        st.code(json.dumps(explanation, ensure_ascii=False, indent=2, sort_keys=True))


def page_neural(s: System) -> None:
    st.title("🔬 Camada de Tradução Neural")
    st.markdown("Gerencie calibração, plasticidade e modelos de tradução neural.")

    api = s.neural_api
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🎯 Calibração")
        st.write(f"**Plasticidade:** {api.plasticity:.2f}")
        st.write(f"**Modelo carregado:** {'Sim' if api.onnx_model is not None else 'Não'}")
        st.write(f"**Backend de decodificação:** `{api.backend}`")
        if api.onnx_model is not None:
            st.write(f"**Artefato ONNX:** `{api.config.onnx_model_path}`")
            st.write(
                f"**Canais:** {', '.join(api.onnx_model.channels)} · "
                f"janela {api.onnx_model.window_seconds:.2f} s"
            )
        st.write(f"**Mapa de calibração:** {len(_internal(api, '_calibration_map', {}))} entradas")
        st.write(f"**EA da sessão:** {'pronto' if api.ea_ready else 'sem referência'}")
        if api.ea_ready:
            drift_note = " ⚠️ recalibrar" if api.ea_drift_warning else ""
            st.write(f"**Deriva do EA:** {api.ea_drift:.3f}{drift_note}")
            if api.ea_drift_warning:
                st.warning(
                    "A covariância atual se afastou da referência de EA. "
                    "Recalibre a sessão ou verifique os eletrodos."
                )
            if api.ea_transfer_warning:
                st.warning(
                    "Perfil EA carregado não se ajusta à sessão atual "
                    f"(drift de transferência {api.ea_transfer_drift:.2f} > "
                    f"{api.config.ea_transfer_drift_threshold:.2f}). "
                    "Recalibre o EA antes de usar o loop fechado."
                )
        quality = api.window_quality
        if quality:
            st.write(
                f"**Qualidade dos canais:** {quality['effective_channels']} efetivos · "
                f"razão limpa {quality['clean_ratio']:.2f}"
            )
            if quality.get("rejected"):
                st.warning(f"Canais rejeitados: {', '.join(quality['rejected'])}")
        profile = api.latency_profile()
        if "decode_total" in profile:
            total_profile = profile["decode_total"]
            st.write(
                f"**Latência de decodificação:** média {total_profile['mean_ms']:.2f} ms · "
                f"p95 {total_profile['p95_ms']:.2f} ms ({total_profile['count']} amostras)"
            )

        label = st.text_input("Rótulo da calibração", value="focus", key="calib_label").strip()
        if st.button("🔄 Recalibrar", key="calibrate", **STRETCH):
            if not label:
                st.warning("Informe um rótulo.")
            else:
                signal = (
                    s.bci.read_signal()
                    if bci_connected(s)
                    else NeuralSignal(
                        channels=[0.0] * s.bci.get_channel_count(),
                        sample_rate=s.bci.get_sample_rate(),
                    )
                )
                window = ea_window(s, api)
                if window is None:
                    st.warning(
                        "Sem janela de sinal para o EA. Conecte o BCI ou decodifique "
                        "algumas janelas antes de recalibrar."
                    )

                def recalibrate() -> None:
                    if window is not None:
                        api.update_euclidean_alignment(window)
                    api.calibrate(signal, label)

                if run_action("Recalibrar", recalibrate, f"Recalibração concluída ({label})"):
                    st.rerun()

        st.divider()
        st.subheader("💾 Perfil EA da sessão")
        st.caption("Salva só a referência e o whitener do EA, sem o sinal bruto.")
        ea_path = st.text_input(
            "Arquivo do perfil EA", value="data/ea_reference.joblib", key="ea_profile_path"
        ).strip()
        save_col, load_col = st.columns(2)
        if save_col.button("💾 Salvar EA", key="ea_save", **STRETCH):
            if not ea_path:
                st.warning("Informe o caminho do perfil EA.")
            elif not api.ea_ready:
                st.warning("Sem referência de EA para salvar. Recalibre primeiro.")
            elif run_action(
                "Salvar perfil EA",
                lambda: api.save_ea_reference(
                    ea_path,
                    metadata={"subject_id": "dashboard"},
                    audit_log=s.audit_log,
                    actor="dashboard",
                ),
                "Perfil EA salvo",
            ):
                st.rerun()
        if load_col.button("📂 Carregar EA", key="ea_load", **STRETCH):
            if not ea_path:
                st.warning("Informe o caminho do perfil EA.")
            else:
                def load_ea() -> None:
                    if not api.load_ea_reference(
                        ea_path, audit_log=s.audit_log, actor="dashboard"
                    ):
                        msg = "arquivo de perfil EA inválido ou ausente"
                        raise ValueError(msg)

                if run_action("Carregar perfil EA", load_ea, "Perfil EA carregado"):
                    st.rerun()

        st.divider()
        st.subheader("👤 Perfil de sujeito")
        st.caption(
            "Salva o perfil calibrado com dataset e coorte. A senha é opcional."
        )
        subject_path = st.text_input(
            "Arquivo do perfil de sujeito",
            value="data/subject_profile.joblib",
            key="subject_profile_path",
        ).strip()
        subject_dataset = st.text_input(
            "Dataset do perfil", value="", key="subject_dataset"
        ).strip()
        subject_cohort = st.text_input(
            "Coorte do perfil", value="", key="subject_cohort"
        ).strip()
        subject_password = st.text_input(
            "Senha do perfil (opcional)",
            value="",
            type="password",
            key="subject_profile_password",
        )
        subj_save_col, subj_load_col = st.columns(2)
        if subj_save_col.button("💾 Salvar sujeito", key="subject_save", **STRETCH):
            if not subject_path:
                st.warning("Informe o caminho do perfil de sujeito.")
            else:
                metadata = {
                    key: value
                    for key, value in {
                        "dataset": subject_dataset,
                        "cohort": subject_cohort,
                    }.items()
                    if value
                }

                def save_subject() -> None:
                    saved = save_subject_profile(
                        api,
                        subject_path,
                        password=subject_password or None,
                        metadata=metadata or None,
                        audit_log=s.audit_log,
                        actor="dashboard",
                    )
                    if not saved:
                        msg = "não foi possível salvar o perfil de sujeito"
                        raise ValueError(msg)

                if run_action("Salvar perfil de sujeito", save_subject, "Perfil salvo"):
                    st.rerun()
        if subj_load_col.button("📂 Carregar sujeito", key="subject_load", **STRETCH):
            if not subject_path:
                st.warning("Informe o caminho do perfil de sujeito.")
            else:
                def load_subject() -> None:
                    result = load_subject_profile(
                        api,
                        subject_path,
                        password=subject_password or None,
                        audit_log=s.audit_log,
                        actor="dashboard",
                    )
                    if not result.success:
                        raise ValueError(result.message)

                if run_action("Carregar perfil de sujeito", load_subject, "Perfil carregado"):
                    st.rerun()

    with col2:
        st.subheader("🧠 Aprendizado")
        current = float(getattr(api, "learning_rate", 0.1))
        rate = st.slider("Taxa de Aprendizado", 0.0, 1.0, current, 0.05, key="learn_rate")
        if st.button("📈 Aplicar Taxa", key="apply_rate", **STRETCH):
            api.learning_rate = rate
            add_alert("INFO", f"Taxa de aprendizado definida para {rate:.2f}")
            st.rerun()

        st.divider()
        st.subheader("🛑 Abstenção por confiança")
        st.caption(
            "Confiança abaixo do limiar vira idle_observe com metadata abstained. "
            "0 desliga."
        )
        abs_current = float(api.config.abstention_threshold)
        abs_value = st.slider(
            "Limiar de abstenção", 0.0, 1.0, abs_current, 0.05, key="abstention_threshold"
        )
        if st.button("Aplicar Limiar", key="apply_abstention", **STRETCH):
            api.config.abstention_threshold = float(abs_value)
            add_alert("INFO", f"Limiar de abstenção definido para {abs_value:.2f}")
            st.rerun()

    st.divider()
    st.subheader("🧭 Explicabilidade da última decisão")
    st.caption(
        "Motivo declarado de abstenção/bloqueio: rastreio determinístico no "
        "momento da decisão, sem atribuição causal retroativa."
    )
    if st.button("🧪 Decodificar janela atual", key="neural_decode", **STRETCH):
        signal = (
            s.bci.read_signal()
            if bci_connected(s)
            else NeuralSignal(
                channels=[0.0] * s.bci.get_channel_count(),
                sample_rate=s.bci.get_sample_rate(),
            )
        )
        try:
            packet = api.decode(signal, ConsentLevel.READ_ONLY)
        except Exception as exc:
            st.error(f"Decodificação: {exc}")
        else:
            st.session_state["neural_decode_summary"] = {
                "intent": packet.intent,
                "confidence": round(float(packet.confidence), 3),
            }
    summary = st.session_state.get("neural_decode_summary")
    if isinstance(summary, dict):
        st.write(
            f"**Última decodificação:** `{summary['intent']}` · "
            f"confiança {summary['confidence']}"
        )
    render_decision_explanation(api.last_explanation)

    st.divider()
    render_guided_capture(s, api)
    st.divider()
    render_confidence_panel()


def page_bci(s: System) -> None:
    st.title("📡 Driver BCI - Interface Neural")
    st.markdown("Gerencie a conexão com drivers de interface cérebro-computador.")

    if "_sim_bci" not in st.session_state:
        st.session_state["_sim_bci"] = s.bci

    driver_kind = st.selectbox(
        "Tipo de driver", ["Simulado", "LSL Stream"], key="bci_driver_kind"
    )

    if driver_kind == "Simulado":
        if not isinstance(s.bci, SimulatedBCIDriver):
            try:
                s.bci.disconnect()
            except Exception:
                logger.debug("disconnect ignored", exc_info=True)
            s.bci = st.session_state["_sim_bci"]
            if not bci_connected(s):
                try:
                    s.bci.connect()
                except Exception:
                    logger.debug("connect ignored", exc_info=True)
        _render_bci_simulated(s)
        return

    _render_bci_lsl(s)


def _render_bci_lsl(s: System) -> None:
    st.markdown("Receba sinal de qualquer stream LSL na rede local.")

    receiver: LSLReceiver | None = st.session_state.get("_lsl_receiver")
    if receiver is None:
        receiver = LSLReceiver(stream_name=None, timeout=2.0)
        st.session_state["_lsl_receiver"] = receiver

    connected = bool(getattr(receiver, "_connected", False))

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("🔌 Conexão LSL")
        stream_name = st.text_input(
            "Nome do stream (opcional)", value="", key="lsl_stream_name"
        ).strip()
        stream_type = st.text_input("Tipo", value="EEG", key="lsl_stream_type").strip() or "EEG"
        timeout = st.number_input(
            "Timeout (s)", min_value=0.5, max_value=30.0, value=2.0, key="lsl_timeout"
        )
        if st.button("🔗 Conectar", key="lsl_connect", disabled=connected, **STRETCH):
            receiver = LSLReceiver(
                stream_name=stream_name or None,
                stream_type=stream_type,
                timeout=float(timeout),
            )
            st.session_state["_lsl_receiver"] = receiver
            try:
                ok = receiver.connect()
            except Exception as exc:
                st.error(f"Conectar LSL: {exc}")
                ok = False
            if ok:
                s.bci = receiver
                add_alert("SUCCESS", "LSL Stream conectado")
                st.rerun()
            else:
                st.warning("Stream LSL não encontrado. Verifique nome/tipo/rede.")

        if st.button("❌ Desconectar", key="lsl_disconnect", disabled=not connected, **STRETCH):
            try:
                receiver.disconnect()
            except Exception:
                logger.debug("disconnect ignored", exc_info=True)
            s.bci = st.session_state["_sim_bci"]
            add_alert("INFO", "LSL Stream desconectado")
            st.rerun()

        if st.button("🔄 Reconectar", key="lsl_reconnect", disabled=not connected, **STRETCH):
            try:
                ok = receiver.reconnect()
            except Exception as exc:
                st.error(f"Reconectar LSL: {exc}")
                ok = False
            if ok:
                add_alert("SUCCESS", "LSL Stream reconectado")
            else:
                st.warning("Falha ao reconectar LSL.")
            st.rerun()

    with col2:
        st.subheader("📊 Stream LSL")
        if not connected:
            st.info("Conecte o stream LSL para visualizar sinais.")
        else:
            st.write("**Status:** Conectado")
            st.write(f"**Canais:** {receiver.get_channel_count()}")
            st.write(f"**Taxa:** {receiver.get_sample_rate()} Hz")
            names = receiver.get_channel_names()
            if names:
                named = ", ".join(names[:12])
                suffix = "..." if len(names) > 12 else ""  # noqa: PLR2004
                st.write(f"**Canais nomeados:** {named}{suffix}")
            try:
                signal = receiver.read_signal()
                channels = list(signal.channels)
                mean_abs = sum(abs(c) for c in channels) / len(channels) if channels else 0.0
                st.write(f"**Timestamp:** {signal.timestamp}")
                st.write(f"**Qualidade:** {signal.quality:.2f}")
                st.write(f"**Amplitude média (|x|):** {mean_abs:.2f} µV")
                if channels:
                    st.bar_chart(
                        [{"Canal": f"C{i + 1}", "µV": v} for i, v in enumerate(channels)],
                        x="Canal",
                        y="µV",
                        height=200,
                    )
            except Exception as exc:
                st.warning(f"Falha ao ler sinal: {exc}")

    st.divider()
    st.subheader("⏺️ Gravação e replay de sessão")
    if st.button("⏺️ Gravar 1 s de sessão", key="bci_record", **STRETCH):
        def record_bci_session() -> None:
            active = s.bci
            rate = int(active.get_sample_rate())
            recorder = SessionRecorder(
                sampling_rate=float(rate),
                metadata={"device": "lsl" if isinstance(active, LSLReceiver) else "simulated"},
            )
            recorder.start({"source": "dashboard_bci"})
            for _ in range(max(rate, 1)):
                sig = active.read_signal()
                packet = s.neural_api.decode(sig, ConsentLevel.READ_ONLY)
                recorder.record_signal(sig, packet)
            recording = recorder.stop()
            out_dir = BASE_DIR / "data" / "sessions"
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / f"session_{datetime.now():%Y%m%d_%H%M%S}.json"
            recording.save(path)
            st.session_state["last_session_path"] = str(path)

        if run_action("Gravar sessão", record_bci_session, "Sessão gravada"):
            st.rerun()

    last_session = st.session_state.get("last_session_path")
    if last_session and Path(last_session).is_file():
        try:
            rec = SessionRecording.load(last_session)
        except Exception as exc:
            st.warning(f"Sessão salva ilegível: {exc}")
        else:
            intents: dict[str, int] = {}
            for frame in rec.frames:
                intents[frame.intent] = intents.get(frame.intent, 0) + 1
            st.write(
                f"**Última sessão:** `{Path(last_session).name}` · "
                f"{len(rec.frames)} frames · {intents}"
            )
            rows = [
                {
                    "Hora": datetime.fromtimestamp(frame.timestamp).strftime("%H:%M:%S"),
                    "Intenção": frame.intent,
                    "Confiança": round(frame.confidence, 3),
                    "Artifact gate": frame.artifact_gate,
                }
                for frame in rec.frames[:20]
            ]
            st.dataframe(rows, hide_index=True, **STRETCH)
            if st.button("▶️ Reproduzir sessão", key="bci_replay", **STRETCH):
                replayed = SessionReplayer(rec).replay_all()
                st.session_state["last_session_replay"] = len(replayed)
                add_alert("INFO", f"Replay de {len(replayed)} frames concluído")
                st.rerun()
            if st.session_state.get("last_session_replay"):
                st.success(
                    f"Replay concluído: {st.session_state['last_session_replay']} frames "
                    "reproduzidos."
                )
            st.caption("Replay determinístico também via `nios replay <arquivo>`.")


def _render_bci_simulated(s: System) -> None:
    pass

    connected = bci_connected(s)
    col1, col2 = st.columns(2)

    with col1:
        st.subheader("🔌 Conexão")
        st.write(f"**Status:** {'Conectado' if connected else 'Desconectado'}")
        st.write("**Tipo:** Simulado")
        st.write(f"**Canais:** {s.bci.get_channel_count()}")
        st.write(f"**Taxa de Amostragem:** {s.bci.get_sample_rate()} Hz")

        left, right = st.columns(2)
        with left:
            if st.button("🔗 Conectar", key="bci_connect", disabled=connected, **STRETCH):
                if run_action("Conectar BCI", s.bci.connect, "BCI Driver conectado"):
                    st.rerun()
        with right:
            if st.button("❌ Desconectar", key="bci_disconnect", disabled=not connected, **STRETCH):
                if run_action("Desconectar BCI", s.bci.disconnect, "BCI Driver desconectado"):
                    st.rerun()

    with col2:
        st.subheader("📊 Sinal Neural")
        if not connected:
            st.info("Conecte o driver para visualizar sinais.")
            return
        signal = s.bci.read_signal()
        channels = list(signal.channels)
        mean_abs = sum(abs(c) for c in channels) / len(channels) if channels else 0.0
        st.write(f"**Timestamp:** {signal.timestamp}")
        st.write(f"**Canais:** {len(channels)}")
        st.write(f"**Qualidade:** {signal.quality:.2f}")
        st.write(f"**Amplitude média (|x|):** {mean_abs:.2f} µV")
        if channels:
            st.bar_chart(
                [{"Canal": f"C{i + 1}", "µV": v} for i, v in enumerate(channels)],
                x="Canal",
                y="µV",
                height=200,
            )

    st.divider()
    st.subheader("⏺️ Gravação e replay de sessão")
    if st.button("⏺️ Gravar 1 s de sessão", key="bci_record", **STRETCH):
        def record_bci_session() -> None:
            rate = int(s.bci.get_sample_rate())
            recorder = SessionRecorder(
                sampling_rate=float(rate), metadata={"device": "simulated"}
            )
            recorder.start({"source": "dashboard_bci"})
            for _ in range(max(rate, 1)):
                sig = s.bci.read_signal()
                packet = s.neural_api.decode(sig, ConsentLevel.READ_ONLY)
                recorder.record_signal(sig, packet)
            recording = recorder.stop()
            out_dir = BASE_DIR / "data" / "sessions"
            out_dir.mkdir(parents=True, exist_ok=True)
            path = out_dir / f"session_{datetime.now():%Y%m%d_%H%M%S}.json"
            recording.save(path)
            st.session_state["last_session_path"] = str(path)

        if run_action("Gravar sessão", record_bci_session, "Sessão gravada"):
            st.rerun()

    last_session = st.session_state.get("last_session_path")
    if last_session and Path(last_session).is_file():
        try:
            rec = SessionRecording.load(last_session)
        except Exception as exc:
            st.warning(f"Sessão salva ilegível: {exc}")
        else:
            intents: dict[str, int] = {}
            for frame in rec.frames:
                intents[frame.intent] = intents.get(frame.intent, 0) + 1
            st.write(
                f"**Última sessão:** `{Path(last_session).name}` · "
                f"{len(rec.frames)} frames · {intents}"
            )
            rows = [
                {
                    "Hora": datetime.fromtimestamp(frame.timestamp).strftime("%H:%M:%S"),
                    "Intenção": frame.intent,
                    "Confiança": round(frame.confidence, 3),
                    "Artifact gate": frame.artifact_gate,
                }
                for frame in rec.frames[:20]
            ]
            st.dataframe(rows, hide_index=True, **STRETCH)
            if st.button("▶️ Reproduzir sessão", key="bci_replay", **STRETCH):
                replayed = SessionReplayer(rec).replay_all()
                st.session_state["last_session_replay"] = len(replayed)
                add_alert("INFO", f"Replay de {len(replayed)} frames concluído")
                st.rerun()
            if st.session_state.get("last_session_replay"):
                st.success(
                    f"Replay concluído: {st.session_state['last_session_replay']} frames "
                    "reproduzidos."
                )
            st.caption("Replay determinístico também via `nios replay <arquivo>`.")


def process_batch(s: System, size: int, **packet_args: Any) -> tuple[int, int]:
    """Gera, roteia e autoriza ``size`` pacotes. Retorna (autorizados, bloqueados)."""
    allowed = 0
    for _ in range(size):
        packet = CognitivePacket(source="control_panel_simulator", **packet_args)
        decision = s.kernel.route_packet(packet)
        authorized = bool(s.firewall.authorize_stimulation(packet))
        record_packet_event(packet, decision, authorized)
        allowed += int(authorized)
    return allowed, size - allowed


def page_simulator(s: System) -> None:
    st.title("🎮 Simulador Interativo")
    st.markdown("Gere pacotes cognitivos, roteie pelo kernel e autorize pelo firewall.")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("⚙️ Configuração do Pacote")
        domain = select_enum("Domínio", CognitiveDomain, "sim_domain")
        intent = st.text_input("Intenção", value="process", key="sim_intent").strip()
        consent = select_enum("Consentimento", ConsentLevel, "sim_consent")
        confidence = st.slider("Confiança", 0.0, 1.0, 0.7, 0.1, key="sim_confidence")
        priority = st.slider("Prioridade", 1, 10, 5, key="sim_priority")
        batch = int(
            st.number_input("Tamanho do Lote", min_value=1, max_value=100, value=1, key="sim_batch")
        )

        if st.button("🚀 Processar Lote", key="sim_run", type="primary", **STRETCH):
            if not intent:
                st.warning("Informe a intenção do pacote.")
            else:
                try:
                    allowed, blocked = process_batch(
                        s,
                        batch,
                        intent=intent,
                        confidence=confidence,
                        priority=priority,
                        consent_level=consent,
                        domain=domain,
                    )
                except Exception as exc:
                    logger.exception("Falha ao processar lote")
                    st.error(f"Processar lote: {exc}")
                else:
                    add_alert(
                        "SUCCESS",
                        f"Lote de {batch} pacote(s): {allowed} autorizado(s), "
                        f"{blocked} bloqueado(s)",
                    )
                    st.rerun()

    with col2:
        st.subheader("📜 Histórico de Pacotes")
        render_packet_table(20)


def page_research_lab(_: System) -> None:
    # Import tardio: uma falha no laboratório não derruba o painel inteiro.
    try:
        from nios.labs.research_lab import render  # noqa: PLC0415
    except Exception as exc:
        logger.exception("Falha ao carregar o Neural Research Lab")
        st.error(f"Neural Research Lab indisponível: {exc}")
        return
    render()


def page_meta_scheduler(s: System) -> None:
    """Widget do Meta-Escalonador de Decodificadores (v2.13)."""
    try:
        from nios.labs.research_lab import render_meta_scheduler_tab  # noqa: PLC0415
    except Exception as exc:
        logger.exception("Falha ao carregar o Meta-Escalonador")
        st.error(f"Meta-Escalonador indisponível: {exc}")
        return
    # Anexa o meta_scheduler do kernel/API ao estado da sessão, quando existir.
    try:
        kernel = getattr(s, "kernel", None)
        if kernel is not None and getattr(kernel, "meta_scheduler", None) is not None:
            st.session_state.setdefault("kernel_meta_scheduler", kernel.meta_scheduler)
        api = getattr(s, "neural_api", None)
        if api is not None and getattr(api, "meta_scheduler", None) is not None:
            st.session_state.setdefault("api_meta_scheduler", api.meta_scheduler)
    except Exception:  # noqa: S110
        pass
    render_meta_scheduler_tab()


# Aliases de conveniência para a página do Meta-Escalonador.
page_meta = page_meta_scheduler
page_meta_decoder = page_meta_scheduler
page_meta_decoders = page_meta_scheduler
page_arbitration = page_meta_scheduler
page_meta_escalador = page_meta_scheduler
page_meta_escalonador = page_meta_scheduler


def packet_history_csv() -> str:
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(PACKET_COLUMNS))
    writer.writeheader()
    writer.writerows(st.session_state.packet_history)
    return buffer.getvalue()


def page_reports(s: System) -> None:
    st.title("📋 Relatórios do Sistema")
    st.markdown("Exporte métricas, logs de auditoria e histórico de pacotes.")

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    km = s.kernel.metrics
    fm = s.firewall.metrics
    entries = memory_entries(s)

    report = {
        "timestamp": datetime.now().isoformat(),
        "kernel": {
            "total_packets_routed": km.total_packets_routed,
            "average_latency_ms": km.average_latency_ms,
            "privacy_preserving_routes": km.privacy_preserving_routes,
            "routing_by_target": {
                getattr(t, "value", str(t)): n for t, n in km.routing_by_target.items()
            },
        },
        "firewall": {k: fm[k] for k in ("allowed", "blocked", "sandboxed")},
        "bus": {"subscribers": sum(bus_subscriber_counts(s).values())},
        "memory": {
            "total": len(entries),
            "users": len({e.user_id for e in entries}),
            "encrypted": sum(1 for e in entries if e.encrypted),
        },
    }

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("📊 Métricas do Sistema")
        st.json(report)
        st.download_button(
            "⬇️ Baixar Relatório (JSON)",
            data=json.dumps(report, indent=2, ensure_ascii=False),
            file_name=f"nios_report_{stamp}.json",
            mime="application/json",
            **STRETCH,
        )

    with col2:
        st.subheader("📜 Log de Auditoria")
        audit = s.firewall.get_audit_log()
        if audit:
            lines = [
                f"{datetime.fromtimestamp(e.timestamp):%Y-%m-%d %H:%M:%S} | {e.domain.value} | "
                f"{e.intent} | {e.consent_level.value} | {'ALLOW' if e.allowed else 'BLOCK'} | "
                f"{e.reason} | risk={e.risk_score:.2f}"
                for e in audit
            ]
            st.download_button(
                "⬇️ Baixar Log de Auditoria (TXT)",
                data="\n".join(lines),
                file_name=f"nios_audit_{stamp}.txt",
                mime="text/plain",
                **STRETCH,
            )
        else:
            st.info("Nenhum evento de auditoria para exportar.")

        st.subheader("📦 Histórico de Pacotes")
        if st.session_state.packet_history:
            st.download_button(
                "⬇️ Baixar Histórico de Pacotes (CSV)",
                data=packet_history_csv(),
                file_name=f"nios_packets_{stamp}.csv",
                mime="text/csv",
                **STRETCH,
            )
        else:
            st.info("Nenhum pacote processado para exportar.")


# ---------------------------------------------------------------------------
# CLI Agentic síncrona (mesmo fluxo de `nios agent run`)
# ---------------------------------------------------------------------------
def render_agent_result(result: dict[str, Any]) -> None:
    """Mostra plano, bloqueios, decisões, rollback e trajetória de uma execução."""
    if not isinstance(result, dict):
        return
    mode = "dry-run (não executou)" if result.get("dry_run") else "execução"
    st.write(
        f"**Modo:** {mode} · **Adapter:** `{result.get('adapter_id')}` · "
        f"**Resultado:** `{result.get('outcome')}`"
    )
    st.caption(
        f"Intenção: `{result.get('intent')}` · template: {result.get('template')} · "
        f"método: {result.get('intent_method')} · "
        f"plan_hash: `{result.get('plan_hash') or '—'}`"
    )
    if result.get("validated"):
        st.subheader("🧭 Plano validado e decisões")
    else:
        st.subheader("🚫 Plano rejeitado")
    steps = result.get("steps") or []
    if steps:
        step_keys = (
            "step_id",
            "action",
            "tier",
            "status",
            "allowed",
            "reason",
            "requires_confirmation",
        )
        st.dataframe([{key: step.get(key) for key in step_keys} for step in steps])
    else:
        st.caption("Sem passos.")

    st.subheader("⛔ Bloqueios")
    blocks = result.get("blocks") or []
    if blocks:
        st.dataframe([dict(block) for block in blocks])
    else:
        st.caption("Nenhum bloqueio.")

    st.subheader("↩️ Rollback")
    rollback = result.get("rollback") or []
    if rollback:
        st.dataframe([dict(item) for item in rollback])
    else:
        st.caption("Nenhum rollback.")

    metadata = result.get("metadata")
    fused = None
    if isinstance(metadata, dict):
        fused = metadata.get("fused_intent")
    if isinstance(fused, dict):
        st.subheader("🔀 Fusão multimodal")
        st.write(
            f"**Intenção fundida:** `{fused.get('fused_intent')}` · "
            f"**status:** `{fused.get('status')}` · "
            f"**regra:** `{fused.get('arbitration_rule')}` · "
            f"**confiança:** `{fused.get('multimodal_confidence')}`"
        )
        if fused.get("hold_reason"):
            st.caption(f"hold_reason: {fused.get('hold_reason')}")
        if fused.get("abstention_reason"):
            st.caption(f"abstention_reason: {fused.get('abstention_reason')}")

    st.subheader("🧾 Trajetória")
    events = result.get("events") or []
    if events:
        st.dataframe(
            [
                {
                    "sequence": event.get("sequence"),
                    "kind": event.get("kind"),
                    "timestamp": event.get("timestamp"),
                    "payload": json.dumps(
                        event.get("payload", {}), ensure_ascii=False, sort_keys=True
                    ),
                }
                for event in events
            ]
        )
    else:
        st.caption("Sem eventos.")
    with st.expander("Eventos (JSON)"):
        st.code(json.dumps(events, ensure_ascii=False, indent=2, sort_keys=True))


def page_agent(s: System) -> None:
    """Página do agente: consome o mesmo fluxo de eventos da CLI."""
    del s
    from nios.agentic.runner import run_agent  # noqa: PLC0415

    st.title("🤖 Agente")
    st.markdown(
        "Plano validado, decisões, bloqueios, rollback e trajetória. "
        "Dry-run é o padrão e não executa ferramentas; tier 4 é sempre bloqueado."
    )
    task = st.text_input(
        "Tarefa",
        key="agent_task",
        placeholder="ex.: escrever relatório de status",
    )
    adapter = st.selectbox(
        "Adaptador", options=["mock", "external"], key="agent_adapter"
    )
    endpoint = st.text_input(
        "Endpoint do adaptador externo (arquivo JSON local, sem rede)",
        value="",
        key="agent_endpoint",
    )
    dry_run = st.checkbox(
        "Dry-run (não executa)", value=True, key="agent_dry_run"
    )
    fusion = st.checkbox(
        "Fusão multimodal (veto biológico)", value=False, key="agent_fusion"
    )
    consent = st.selectbox(
        "Consentimento",
        options=["read_only", "write_only", "full", "none"],
        key="agent_consent",
    )
    if st.button("▶️ Rodar agente", key="agent_run_button", **STRETCH):
        try:
            run = run_agent(
                str(task),
                adapter=str(adapter),
                endpoint=str(endpoint).strip() or None,
                dry_run=bool(dry_run),
                consent=str(consent),
                source="dashboard",
                fusion=bool(fusion),
            )
        except (OSError, ValueError) as exc:
            st.error(f"Agente: {exc}")
        else:
            st.session_state["agent_run"] = run.to_dict()
    result = st.session_state.get("agent_run")
    if isinstance(result, dict):
        render_agent_result(result)
    else:
        st.info("Nenhuma execução ainda. Informe a tarefa e rode o agente.")


# ---------------------------------------------------------------------------
# Roteamento de páginas
# ---------------------------------------------------------------------------
PAGES: dict[str, Callable[[System], None]] = {
    "📈 Visão Geral": page_overview,
    "⚡ Kernel Cognitivo": page_kernel,
    "🔒 Neural Firewall": page_firewall,
    "🚌 Cognitive Bus": page_bus,
    "💾 Memória de Silício": page_memory,
    "👤 Identity Manager": page_identity,
    "🏪 Marketplace": page_marketplace,
    "🔬 Camada Neural": page_neural,
    "🧪 Neural Research Lab": page_research_lab,
    "🧠 Meta-Escalonador": page_meta_scheduler,
    "📡 Driver BCI": page_bci,
    "🎮 Simulador": page_simulator,
    "🤖 Agente": page_agent,
    "📋 Relatórios": page_reports,
}
LIVE_PAGES = {"📈 Visão Geral", "📡 Driver BCI"}


def main() -> None:
    init_session_state()
    try:
        system = build_system()
    except Exception as exc:
        logger.exception("Falha ao inicializar o NIOS")
        st.error(f"Não foi possível inicializar os componentes do NIOS: {exc}")
        st.stop()

    flush_toasts()
    page = render_sidebar(system, list(PAGES))
    render = PAGES[page]

    # Atualização automática sem bloquear a interface: só a página "viva" é reexecutada.
    if page in LIVE_PAGES and st.session_state.get("auto_refresh"):
        if hasattr(st, "fragment"):
            interval = float(st.session_state.get("refresh_interval", 2.0))
            st.fragment(run_every=interval)(render)(system)
            return
        st.caption("Atualização automática requer Streamlit 1.37 ou superior.")
    render(system)


if __name__ == "__main__":
    main()