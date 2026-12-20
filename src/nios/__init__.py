"""NIOS v2.13 - Neural Interface Operating System.

A brain-computer interface operating system for cognitive symbiosis.
"""

__version__ = "2.14.0"
__author__ = "NIOS Team"
__email__ = "team@nios.dev"

from nios.bridge import (
    BridgePacket,
    NeuralBridgeClient,
    NeuralBridgeServer,
    SdkBundle,
    generate_client_sdk,
    synthetic_packets,
)
from nios.bus import CognitiveBus
from nios.calibration import (
    GuidedCalibrationProtocol,
    calibrate_from_protocol,
    load_subject_profile,
    save_subject_profile,
)
from nios.closed_loop import CenterOutTask, NeurofeedbackEngine
from nios.confidence import (
    apply_temperature,
    brier_score,
    expected_calibration_error,
    fit_temperature,
    reliability_curve,
    threshold_for_error_rate,
)
from nios.continuous_decoder import ContinuousDecoder
from nios.data.cognitive import (
    CognitiveStateDecoder,
    CognitiveStateResult,
    generate_cognitive_trials,
)
from nios.data.hybrid import HybridModeSelector, ModeChoice
from nios.data.neural_dataset_provider import (
    DatasetSource,
    NeuralDatasetProvider,
    NeuralRecord,
)
from nios.drivers import create_driver
from nios.drivers.base import BaseBCIDriver
from nios.drivers.lsl import LSLReceiver, LSLSender
from nios.drivers.simulated import SimulatedBCIDriver
from nios.flight_recorder import (
    RecorderFrame,
    ReplayReport,
    SessionRecorder,
    SessionRecording,
    SessionReplayer,
    load_recording,
    replay_through_api,
)
from nios.grammar import (
    PRESET_RULES,
    GrammarMatch,
    NeuralGrammar,
    SequenceRule,
)
from nios.hardware_profiles import (
    HEADSET_PROFILES,
    ChannelQuality,
    ChannelQualityWeighter,
    ChannelWeights,
    HardwareProfileError,
    HarmonizedSignal,
    HeadsetProfile,
    SignalHarmonizer,
    assess_channel_quality,
    get_headset_profile,
    list_headset_profiles,
    notch_filter,
    resample_signal,
)
from nios.identity import IdentityManager
from nios.interop import (
    BidsExport,
    InteropError,
    export_bids_session,
    import_external_bids,
    load_bids_session,
)
from nios.kernel import CognitiveKernel
from nios.kernel.meta_scheduler import (
    ArbitrationPolicy,
    ArbitrationResult,
    DecoderCapability,
    DecoderDescriptor,
    DecoderRegistry,
    DecoderScore,
    MetaDecoderScheduler,
)
from nios.marketplace.manager import MarketplaceManager
from nios.marketplace.registry import ModuleRegistry
from nios.memory.smfs import SiliconMemoryFS
from nios.modules.language import LanguageModule
from nios.neural_api import (
    STIMULATION_SAFETY_LOCK,
    NeuralAPI,
    StimulationConfirmation,
)
from nios.profiling import LatencyProfiler, LatencySummary
from nios.protocols import (
    NeurofeedbackProtocol,
    ProtocolEngine,
    list_protocols,
    load_protocol,
    validate_protocol,
)
from nios.security.consent import ConsentManager, ConsentRecord
from nios.security.neural_firewall import NeuralFirewall
from nios.sim.advanced_simulator import (
    AdvancedNeuralSimulator,
    ArtifactType,
    NeuralRhythm,
    SimulationScenario,
    SimulatorProfile,
    generate_deterministic_scenario,
)
from nios.types import (
    AuditEntry,
    CalibrationResult,
    CognitiveDomain,
    CognitiveModule,
    CognitivePacket,
    CognitiveResponse,
    ConsentLevel,
    ExecutionTarget,
    FirewallPolicy,
    FirewallRule,
    MemoryEntry,
    MemorySource,
    NeuralSignal,
    PlasticityUpdate,
    RoutingDecision,
)

__all__ = [
    "HEADSET_PROFILES",
    "PRESET_RULES",
    "STIMULATION_SAFETY_LOCK",
    "AdvancedNeuralSimulator",
    "ArbitrationPolicy",
    "ArbitrationResult",
    "ArtifactType",
    "AuditEntry",
    "BaseBCIDriver",
    "BidsExport",
    "BridgePacket",
    "CalibrationResult",
    "CenterOutTask",
    "ChannelQuality",
    "ChannelQualityWeighter",
    "ChannelWeights",
    "CognitiveBus",
    "CognitiveDomain",
    "CognitiveKernel",
    "CognitiveModule",
    "CognitivePacket",
    "CognitiveResponse",
    "CognitiveStateDecoder",
    "CognitiveStateResult",
    "ConsentLevel",
    "ConsentManager",
    "ConsentRecord",
    "ContinuousDecoder",
    "DatasetSource",
    "DecoderCapability",
    "DecoderDescriptor",
    "DecoderRegistry",
    "DecoderScore",
    "ExecutionTarget",
    "FirewallPolicy",
    "FirewallRule",
    "GrammarMatch",
    "GuidedCalibrationProtocol",
    "HardwareProfileError",
    "HarmonizedSignal",
    "HeadsetProfile",
    "HybridModeSelector",
    "IdentityManager",
    "InteropError",
    "LSLReceiver",
    "LSLSender",
    "LanguageModule",
    "LatencyProfiler",
    "LatencySummary",
    "MarketplaceManager",
    "MemoryEntry",
    "MemorySource",
    "MetaDecoderScheduler",
    "ModeChoice",
    "ModuleRegistry",
    "NeuralAPI",
    "NeuralBridgeClient",
    "NeuralBridgeServer",
    "NeuralDatasetProvider",
    "NeuralFirewall",
    "NeuralGrammar",
    "NeuralRecord",
    "NeuralRhythm",
    "NeuralSignal",
    "NeurofeedbackEngine",
    "NeurofeedbackProtocol",
    "PlasticityUpdate",
    "ProtocolEngine",
    "RecorderFrame",
    "ReplayReport",
    "RoutingDecision",
    "SdkBundle",
    "SequenceRule",
    "SessionRecorder",
    "SessionRecording",
    "SessionReplayer",
    "SignalHarmonizer",
    "SiliconMemoryFS",
    "SimulatedBCIDriver",
    "SimulationScenario",
    "SimulatorProfile",
    "StimulationConfirmation",
    "__version__",
    "apply_temperature",
    "assess_channel_quality",
    "brier_score",
    "calibrate_from_protocol",
    "create_driver",
    "expected_calibration_error",
    "export_bids_session",
    "fit_temperature",
    "generate_client_sdk",
    "generate_cognitive_trials",
    "generate_deterministic_scenario",
    "get_headset_profile",
    "import_external_bids",
    "list_headset_profiles",
    "list_protocols",
    "load_bids_session",
    "load_protocol",
    "load_recording",
    "load_subject_profile",
    "notch_filter",
    "reliability_curve",
    "replay_through_api",
    "resample_signal",
    "save_subject_profile",
    "synthetic_packets",
    "threshold_for_error_rate",
    "validate_protocol",
]
