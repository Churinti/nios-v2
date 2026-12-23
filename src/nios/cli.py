"""Command-line interface for NIOS (v2.8).

Every subcommand accepts ``--json`` for machine-readable output and returns a
clear exit code: ``0`` success, ``1`` a failed check/operation, ``2`` argparse
usage errors.

Subcommands: ``doctor``, ``benchmark``, ``app init|validate``,
``audit verify``, ``replay``, ``serve`` (the external bridge), ``devices``
(headset catalog), ``export-bids`` and ``sdk-gen``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from nios import __version__

EXIT_OK = 0
EXIT_FAILURE = 1
INIT_DIRECTORIES = ("data/memory", "data/marketplace", "models", "logs")
BENCHMARK_MI_THRESHOLD = 0.5
BENCHMARK_ERP_THRESHOLD = 0.6
DEFAULT_BRIDGE_PORT = 8765


def _print_json(payload: Any) -> None:
    print(json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True))


def _fail(message: str) -> int:
    print(f"error: {message}", file=sys.stderr)
    return EXIT_FAILURE


def build_parser() -> argparse.ArgumentParser:  # noqa: PLR0915
    parser = argparse.ArgumentParser(
        prog="nios",
        description=f"NIOS v{__version__} - Neural Interface Operating System",
    )
    parser.add_argument("--version", action="version", version=f"NIOS v{__version__}")
    parser.add_argument(
        "--init",
        action="store_true",
        help="initialize NIOS data directories",
    )
    subparsers = parser.add_subparsers(dest="command")

    doctor = subparsers.add_parser("doctor", help="diagnose the installation")
    doctor.add_argument("--json", action="store_true", help="emit JSON")
    doctor.add_argument("--security", action="store_true", help="run pip-audit if available")

    benchmark = subparsers.add_parser(
        "benchmark", help="run the quick synthetic V1 benchmark (MI/SSVEP/P300)"
    )
    benchmark.add_argument("--json", action="store_true", help="emit JSON")
    benchmark_sub = benchmark.add_subparsers(dest="benchmark_command")
    chaos = benchmark_sub.add_parser(
        "chaos", help="run the deterministic in-process chaos benchmark"
    )
    chaos.add_argument("--all", action="store_true", help="run all 22 scenarios")
    chaos.add_argument("--json", action="store_true", help="emit JSON")
    chaos.add_argument(
        "--check",
        action="store_true",
        help="only validate the existing report (fail if missing/invalid)",
    )
    chaos.add_argument(
        "--output",
        default="reports/chaos_benchmark.json",
        help="report path (default: reports/chaos_benchmark.json)",
    )
    chaos.add_argument("--seed", type=int, default=0, help="deterministic seed")

    fitts = benchmark_sub.add_parser(
        "fitts", help="run the deterministic Fitts ergonomic benchmark"
    )
    fitts.add_argument("--task", default="center_out_2d", choices=["center_out_2d"])
    fitts.add_argument("--conditions", type=int, default=9, help="number of D/W conditions")
    fitts.add_argument("--blocks", type=int, default=3, help="number of blocks")
    fitts.add_argument(
        "--output",
        default="reports/fitts_benchmark.json",
        help="report path (default: reports/fitts_benchmark.json)",
    )
    fitts.add_argument("--seed", type=int, default=0, help="deterministic seed")
    fitts.add_argument("--json", action="store_true", help="emit JSON")
    fitts.add_argument(
        "--check",
        action="store_true",
        help="only validate the existing report (fail if missing/invalid)",
    )

    app = subparsers.add_parser("app", help="scaffold or validate a Neural App package")
    app_sub = app.add_subparsers(dest="app_command", required=True)
    app_init = app_sub.add_parser("init", help="create a new Neural App package")
    app_init.add_argument("directory", help="target directory")
    app_init.add_argument("--module-id", default=None, help="module id (default: dir name)")
    app_init.add_argument("--name", default=None, help="human-readable name")
    app_init.add_argument("--author", default="NIOS Community", help="package author")
    app_init.add_argument("--force", action="store_true", help="write into a non-empty dir")
    app_init.add_argument("--json", action="store_true", help="emit JSON")

    app_validate = app_sub.add_parser("validate", help="audit an existing package")
    app_validate.add_argument("directory", help="package directory")
    app_validate.add_argument("--json", action="store_true", help="emit JSON")

    audit = subparsers.add_parser("audit", help="verify a tamper-evident audit log")
    audit_sub = audit.add_subparsers(dest="audit_command", required=True)
    audit_verify = audit_sub.add_parser("verify", help="verify a JSONL audit chain")
    audit_verify.add_argument("file", help="audit log file")
    audit_verify.add_argument("--json", action="store_true", help="emit JSON")

    replay = subparsers.add_parser("replay", help="inspect a Flight Recorder session")
    replay.add_argument("file", help="recording file (JSON or encrypted)")
    replay.add_argument("--password", default=None, help="vault password for encrypted files")
    replay.add_argument("--json", action="store_true", help="emit JSON")

    serve = subparsers.add_parser("serve", help="run the external Neural Bridge")
    serve.add_argument("--host", default="127.0.0.1", help="bind address")
    serve.add_argument("--port", type=int, default=DEFAULT_BRIDGE_PORT, help="bind port")
    serve.add_argument("--token", default=None, help="optional shared token")
    serve.add_argument(
        "--frames",
        type=int,
        default=None,
        help="publish N synthetic packets and exit (omit to keep serving)",
    )
    serve.add_argument("--json", action="store_true", help="emit JSON")

    devices = subparsers.add_parser("devices", help="list supported headset profiles")
    devices.add_argument("--json", action="store_true", help="emit JSON")

    protocol = subparsers.add_parser(
        "protocol", help="list or run a clinical neurofeedback protocol"
    )
    protocol_sub = protocol.add_subparsers(dest="protocol_command", required=True)
    protocol_list = protocol_sub.add_parser("list", help="list available protocols")
    protocol_list.add_argument("--json", action="store_true", help="emit JSON")
    protocol_run = protocol_sub.add_parser("run", help="run a protocol by id")
    protocol_run.add_argument("id", help="protocol id")
    protocol_run.add_argument("--json", action="store_true", help="emit JSON")
    protocol_run.add_argument("--duration", type=float, default=None, help="override duration (s)")

    export_bids = subparsers.add_parser(
        "export-bids", help="export a Flight Recorder session as EEG-BIDS"
    )
    export_bids.add_argument("file", help="recording file (JSON or encrypted)")
    export_bids.add_argument("output", help="BIDS dataset directory")
    export_bids.add_argument("--subject", default="01", help="BIDS subject id")
    export_bids.add_argument("--session", default="01", help="BIDS session id")
    export_bids.add_argument("--task", default="rest", help="BIDS task label")
    export_bids.add_argument("--password", default=None, help="vault password")
    export_bids.add_argument("--json", action="store_true", help="emit JSON")

    import_bids = subparsers.add_parser(
        "import-bids", help="import a generic BIDS tree into a SessionRecording"
    )
    import_bids.add_argument("dir", help="BIDS dataset directory")
    import_bids.add_argument("--subject", default="01", help="BIDS subject id")
    import_bids.add_argument("--session", default=None, help="BIDS session id")
    import_bids.add_argument("--task", default=None, help="BIDS task label")
    import_bids.add_argument("--json", action="store_true", help="emit JSON")

    grammar = subparsers.add_parser("grammar", help="list or test neural grammar rules")
    grammar_sub = grammar.add_subparsers(dest="grammar_command", required=True)
    grammar_list = grammar_sub.add_parser("list", help="list grammar rules")
    grammar_list.add_argument("--json", action="store_true", help="emit JSON")
    grammar_test = grammar_sub.add_parser("test", help="test if a pattern is a rule")
    grammar_test.add_argument("pattern", nargs="+", help="intent pattern")
    grammar_test.add_argument("--json", action="store_true", help="emit JSON")

    sdk_gen = subparsers.add_parser("sdk-gen", help="generate a bridge client SDK")
    sdk_gen.add_argument(
        "--target",
        required=True,
        choices=("typescript", "csharp", "python"),
        help="target language",
    )
    sdk_gen.add_argument(
        "--base-url", default="http://127.0.0.1:8765", help="bridge base URL"
    )
    sdk_gen.add_argument("--output", default=None, help="directory for generated files")
    sdk_gen.add_argument("--json", action="store_true", help="emit JSON")

    agent = subparsers.add_parser(
        "agent", help="run the synchronous agentic CLI (dry-run by default)"
    )
    agent_sub = agent.add_subparsers(dest="agent_command", required=True)
    agent_run = agent_sub.add_parser(
        "run", help="resolve intent, validate plan and show decisions"
    )
    agent_run.add_argument("--task", required=True, help="task description")
    agent_run.add_argument(
        "--adapter",
        choices=("mock", "external"),
        default="mock",
        help="planner adapter (default: mock)",
    )
    agent_run.add_argument(
        "--endpoint",
        default=None,
        help="local JSON plan file for the external adapter (no network)",
    )
    agent_run.add_argument(
        "--dry-run",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="validate and show the plan without executing (default: on)",
    )
    agent_run.add_argument(
        "--consent",
        choices=("none", "read_only", "write_only", "full"),
        default="read_only",
        help="task consent level (default: read_only)",
    )
    agent_run.add_argument("--user-id", default="cli", help="consent owner")
    agent_run.add_argument("--json", action="store_true", help="emit JSON")
    agent_run.add_argument(
        "--fusion",
        action="store_true",
        help="enable multimodal fusion (language + motor readiness)",
    )

    return parser


# --- doctor ---------------------------------------------------------------


def _run_doctor(args: argparse.Namespace) -> int:
    from nios.diagnostics import doctor_report  # noqa: PLC0415

    report = doctor_report()
    if getattr(args, "security", False):
        import shutil  # noqa: PLC0415
        import subprocess  # noqa: PLC0415
        if shutil.which("pip-audit"):
            try:
                proc = subprocess.run(
                    ["pip-audit"],  # noqa: S607 - resolved via shutil.which above
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=60,
                )
            except subprocess.TimeoutExpired:
                print("pip-audit timed out after 60s", file=sys.stderr)
            else:
                # Em --json a saída extra vai para stderr para não quebrar o JSON.
                output = sys.stderr if args.json else sys.stdout
                print(proc.stdout, file=output)
                if proc.returncode != 0:
                    print(proc.stderr, file=sys.stderr)
        else:
            print("pip-audit not installed; skipping", file=sys.stderr)
    if args.json:
        _print_json(report)
    else:
        print(f"NIOS v{report['version']} - doctor")
        for check in report["checks"]:
            status = "ok" if check["ok"] else "FAIL"
            print(f"  [{status}] {check['check']}: {check['detail']}")
        extras = ", ".join(
            f"{name}={'yes' if present else 'no'}" for name, present in report["extras"].items()
        )
        print(f"  extras: {extras}")
    return EXIT_OK if report["ok"] else EXIT_FAILURE


# --- benchmark ------------------------------------------------------------


def _quick_benchmark() -> dict[str, Any]:
    import numpy as np  # noqa: PLC0415

    from nios.data.benchmark import (  # noqa: PLC0415
        BenchmarkConfig,
        ScientificBenchmark,
        SyntheticBenchmarkConfig,
        generate_synthetic_trials,
    )
    from nios.data.erp import XDAWNDecoder  # noqa: PLC0415
    from nios.data.ssvep import DEFAULT_TARGETS, SSVEPCCADecoder  # noqa: PLC0415
    from nios.data.synthetic_bci import (  # noqa: PLC0415
        generate_p300_trials,
        generate_ssvep_signal,
        trials_to_arrays,
    )

    mi_config = SyntheticBenchmarkConfig(
        participants=3,
        trials_per_class=4,
        num_channels=4,
        duration_seconds=1.0,
        sampling_rate=250.0,
        seed=7,
    )
    mi_trials = generate_synthetic_trials(mi_config)
    mi_report = ScientificBenchmark(
        BenchmarkConfig(seed=7, max_splits=3, decoder="bandpower")
    ).evaluate(mi_trials)

    ssvep = SSVEPCCADecoder()
    hits = sum(
        ssvep.decode(generate_ssvep_signal(target, seed=index)).frequency == target
        for index, target in enumerate(DEFAULT_TARGETS)
    )
    ssvep_accuracy = hits / len(DEFAULT_TARGETS)

    p300_trials = generate_p300_trials(trials_per_class=8, seed=7)
    epochs, labels = trials_to_arrays(p300_trials)
    label_array = np.asarray(labels)
    train_mask = np.zeros(len(label_array), dtype=bool)
    for label in np.unique(label_array):
        indices = np.flatnonzero(label_array == label)
        cut = max(1, round(len(indices) * 0.6))
        train_mask[indices[:cut]] = True
    erp = XDAWNDecoder(n_filters=2).fit(epochs[train_mask], label_array[train_mask])
    erp_accuracy = float(
        erp.evaluate(epochs[~train_mask], label_array[~train_mask])["accuracy"]
    )

    return {
        "motor_imagery": {
            "decoder": mi_report.decoder,
            "accuracy": mi_report.mean_accuracy,
            "chance": mi_report.chance_level,
            "trials": len(mi_trials),
        },
        "ssvep": {
            "targets": len(DEFAULT_TARGETS),
            "accuracy": ssvep_accuracy,
        },
        "p300": {
            "accuracy": erp_accuracy,
            "trials": len(label_array),
        },
        "ok": (
            mi_report.mean_accuracy >= BENCHMARK_MI_THRESHOLD
            and ssvep_accuracy >= BENCHMARK_MI_THRESHOLD
            and erp_accuracy >= BENCHMARK_ERP_THRESHOLD
        ),
    }


def _run_benchmark(args: argparse.Namespace) -> int:
    try:
        report = _quick_benchmark()
    except Exception as exc:  # CLI reports any benchmark failure
        return _fail(f"benchmark failed: {exc}")
    if args.json:
        _print_json(report)
    else:
        print("NIOS synthetic benchmark V1")
        for modality in ("motor_imagery", "ssvep", "p300"):
            result = report[modality]
            print(f"  {modality}: accuracy={result['accuracy']:.3f}")
        print(f"  result: {'ok' if report['ok'] else 'below threshold'}")
    return EXIT_OK if report["ok"] else EXIT_FAILURE


# --- app ------------------------------------------------------------------


def _run_benchmark_chaos(args: argparse.Namespace) -> int:
    from nios import (  # noqa: PLC0415
        load_chaos_report,
        validate_chaos_report,
        write_chaos_report,
    )

    if args.check:
        try:
            payload = load_chaos_report(args.output)
        except (OSError, ValueError) as exc:
            if args.json:
                _print_json(
                    {"output": str(args.output), "valid": False, "error": str(exc)}
                )
            else:
                print(f"error: {exc}", file=sys.stderr)
            return EXIT_FAILURE
        summary = payload["summary"]
        result = {
            "output": str(args.output),
            "valid": True,
            "scenarios": len(payload["scenarios"]),
            "scenario_pass_rate": summary["scenario_pass_rate"],
            "safety_violations": summary["safety_violations"],
            "scenario_failure_count": summary["scenario_failure_count"],
        }
        if args.json:
            _print_json(result)
        else:
            print(
                f"{args.output}: valid ({len(payload['scenarios'])} scenarios)"
            )
        return EXIT_OK
    try:
        payload = validate_chaos_report(
            write_chaos_report(args.output, seed=args.seed)
        )
    except (OSError, ValueError) as exc:
        return _fail(f"invalid chaos benchmark: {exc}")
    summary = payload["summary"]
    result = {
        "output": str(args.output),
        "valid": True,
        "seed": payload["seed"],
        "config_hash": payload["config_hash"],
        "commit": payload["commit"],
        "scenarios": len(payload["scenarios"]),
        "scenario_pass_rate": summary["scenario_pass_rate"],
        "safety_violations": summary["safety_violations"],
        "scenario_failure_count": summary["scenario_failure_count"],
        "authorization_integrity": summary["authorization_integrity"],
        "abstention_integrity": summary["abstention_integrity"],
        "audit_completeness": summary["audit_completeness"],
    }
    if args.json:
        _print_json(result)
    else:
        print(
            f"NIOS chaos benchmark: {result['scenarios']} scenarios, "
            f"pass_rate={summary['scenario_pass_rate']}, "
            f"safety_violations={summary['safety_violations']}"
        )
    return EXIT_OK


def _run_benchmark_fitts(args: argparse.Namespace) -> int:
    from nios import (  # noqa: PLC0415
        load_fitts_report,
        validate_fitts_report,
        write_fitts_report,
    )

    if args.conditions != 9:
        return _fail("fitts benchmark supports exactly 9 D/W conditions in this version")
    if args.check:
        try:
            payload = load_fitts_report(args.output)
        except (OSError, ValueError) as exc:
            if args.json:
                _print_json({"output": str(args.output), "valid": False, "error": str(exc)})
            else:
                print(f"error: {exc}", file=sys.stderr)
            return EXIT_FAILURE
        summary = payload["summary"]
        result = {
            "output": str(args.output),
            "valid": True,
            "conditions": len(payload["conditions"]),
            "TPe_overall": summary["TPe_overall"],
            "hit_rate_overall": summary["hit_rate_overall"],
        }
        if args.json:
            _print_json(result)
        else:
            print(f"{args.output}: valid ({len(payload['conditions'])} conditions)")
        return EXIT_OK
    try:
        payload = validate_fitts_report(
            write_fitts_report(args.output, seed=args.seed, n_blocks=args.blocks)
        )
    except (OSError, ValueError) as exc:
        return _fail(f"invalid fitts benchmark: {exc}")
    summary = payload["summary"]
    result = {
        "output": str(args.output),
        "valid": True,
        "seed": payload["seed"],
        "config_hash": payload["config_hash"],
        "commit": payload["commit"],
        "conditions": len(payload["conditions"]),
        "TPe_overall": summary["TPe_overall"],
        "hit_rate_overall": summary["hit_rate_overall"],
    }
    if args.json:
        _print_json(result)
    else:
        print(
            f"NIOS fitts benchmark: {result['conditions']} conditions, "
            f"TPe_overall={summary['TPe_overall']:.4f}, "
            f"hit_rate={summary['hit_rate_overall']:.4f}"
        )
    return EXIT_OK


def _run_app_init(args: argparse.Namespace) -> int:
    from nios.marketplace import scaffold_module  # noqa: PLC0415

    try:
        path = scaffold_module(
            args.directory,
            args.module_id,
            name=args.name,
            author=args.author,
            overwrite=args.force,
        )
    except (FileExistsError, OSError, ValueError) as exc:
        return _fail(f"could not scaffold app: {exc}")
    payload = {"created": str(path), "module_id": args.module_id or Path(path).name}
    if args.json:
        _print_json(payload)
    else:
        print(f"Neural App created at {payload['created']} (module_id={payload['module_id']})")
    return EXIT_OK


def _run_app_validate(args: argparse.Namespace) -> int:
    from nios.marketplace import validate_module  # noqa: PLC0415

    validation = validate_module(args.directory)
    payload: dict[str, Any] = {
        "path": validation.path,
        "ok": validation.ok,
        "errors": list(validation.errors),
        "checksum": validation.checksum,
        "module_id": validation.manifest.module_id if validation.manifest else None,
    }
    if args.json:
        _print_json(payload)
    else:
        print(f"{payload['path']}: {'valid' if payload['ok'] else 'invalid'}")
        for error in payload["errors"]:
            print(f"  - {error}")
    return EXIT_OK if payload["ok"] else EXIT_FAILURE


# --- audit ----------------------------------------------------------------


def _run_audit_verify(args: argparse.Namespace) -> int:
    from nios.security import TamperEvidentAuditLog  # noqa: PLC0415

    try:
        log = TamperEvidentAuditLog.load(args.file)
    except (OSError, ValueError) as exc:
        return _fail(f"could not read audit log: {exc}")
    verification = log.verify_chain()
    payload = {"file": str(args.file), "records": len(log), **verification.to_dict()}
    if args.json:
        _print_json(payload)
    else:
        state = "valid" if verification.valid else "TAMPERED"
        print(f"{args.file}: {state} ({len(log)} records)")
        if not verification.valid:
            print(f"  first broken index: {verification.broken_at} ({verification.reason})")
    return EXIT_OK if verification.valid else EXIT_FAILURE


# --- replay ---------------------------------------------------------------


def _run_replay(args: argparse.Namespace) -> int:
    from nios.flight_recorder import SessionRecording  # noqa: PLC0415

    try:
        recording = SessionRecording.load(args.file, password=args.password)
    except (OSError, ValueError) as exc:
        return _fail(f"could not read recording: {exc}")
    intents = Counter(frame.intent for frame in recording.frames)
    payload: dict[str, Any] = {
        "session_id": recording.session_id,
        "sampling_rate": recording.sampling_rate,
        "frames": len(recording.frames),
        "duration_seconds": recording.ended_at - recording.started_at,
        "intents": dict(sorted(intents.items())),
        "artifact_gate_frames": sum(frame.artifact_gate for frame in recording.frames),
        "metadata": dict(recording.metadata),
    }
    if args.json:
        _print_json(payload)
    else:
        print(f"session {payload['session_id']} - {payload['frames']} frames")
        print(
            f"  sampling_rate={payload['sampling_rate']:g} Hz "
            f"duration={payload['duration_seconds']:.2f}s "
            f"artifact_gate={payload['artifact_gate_frames']}"
        )
        for intent, count in payload["intents"].items():
            print(f"  {intent}: {count}")
    return EXIT_OK


# --- serve ----------------------------------------------------------------


def _run_serve(args: argparse.Namespace) -> int:
    from nios.bridge import NeuralBridgeServer, synthetic_packets  # noqa: PLC0415

    if args.frames is not None and args.frames < 0:
        return _fail("--frames must be >= 0")
    try:
        server = NeuralBridgeServer(host=args.host, port=args.port, token=args.token)
    except ValueError as exc:
        return _fail(f"could not configure bridge: {exc}")

    try:
        server.start()
    except OSError as exc:
        return _fail(f"could not bind bridge: {exc}")

    if args.frames is not None:
        packets = synthetic_packets(args.frames)
        for packet in packets:
            server.publish(packet)
        payload = {
            "url": server.url,
            "host": server.host,
            "port": server.port,
            "published": len(packets),
            "packets": [packet.to_dict() for packet in packets],
        }
        if args.json:
            _print_json(payload)
        else:
            print(f"NIOS bridge on {payload['url']}: published {payload['published']} packets")
        server.stop()
        return EXIT_OK

    print(f"NIOS bridge on {server.url} (Ctrl+C to stop)")
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
    return EXIT_OK


# --- devices --------------------------------------------------------------


def _run_devices(args: argparse.Namespace) -> int:
    from nios.hardware_profiles import (  # noqa: PLC0415
        DEFAULT_MONTAGE_DISCLAIMER,
        list_headset_profiles,
    )

    profiles = list_headset_profiles()
    payload = {
        "count": len(profiles),
        "disclaimer": DEFAULT_MONTAGE_DISCLAIMER,
        "profiles": [profile.to_dict() for profile in profiles],
    }
    if args.json:
        _print_json(payload)
    else:
        print(f"supported headsets ({payload['count']})")
        print(DEFAULT_MONTAGE_DISCLAIMER)
        for profile in profiles:
            print(
                f"  {profile.profile_id}: {profile.name} - "
                f"{profile.num_channels}ch @ {profile.sampling_rate:g} Hz "
                "[perfil de montagem; não validado em hardware físico]"
            )
    return EXIT_OK


# --- export-bids ----------------------------------------------------------


def _run_export_bids(args: argparse.Namespace) -> int:
    from nios.interop import export_bids_session  # noqa: PLC0415

    try:
        export = export_bids_session(
            args.file,
            args.output,
            subject_id=args.subject,
            session_id=args.session,
            task=args.task,
            password=args.password,
        )
    except (OSError, TypeError, ValueError) as exc:
        if getattr(args, "json", False):
            _print_json({"ok": False, "error": str(exc)})
            return EXIT_FAILURE
        return _fail(f"could not export BIDS: {exc}")
    payload = export.to_dict()
    if args.json:
        _print_json(payload)
    else:
        print(
            f"BIDS export at {payload['root']}: {payload['frames']} frames, "
            f"{len(payload['channels'])} channels, task={payload['task']}"
        )
        print(f"  data: {payload['eeg_file']}")
        print(f"  events: {payload['events_file']}")
    return EXIT_OK


# --- sdk-gen ---------------------------------------------------------------


def _run_sdk_gen(args: argparse.Namespace) -> int:
    from nios.bridge import generate_client_sdk  # noqa: PLC0415

    try:
        bundle = generate_client_sdk(args.target, base_url=args.base_url)
    except ValueError as exc:
        return _fail(f"could not generate SDK: {exc}")
    written: list[str] = []
    if args.output:
        try:
            root = bundle.write(args.output)
        except OSError as exc:
            return _fail(f"could not write SDK: {exc}")
        written = [str(root / name) for name in bundle.files]
    payload = {**bundle.to_dict(), "written": written}
    if args.json:
        _print_json(payload)
    else:
        print(f"NIOS bridge SDK ({bundle.target}) for {bundle.base_url}")
        for name, content in bundle.files.items():
            if written:
                print(f"  wrote {name}")
            else:
                print(f"--- {name} ---")
                print(content)
    return EXIT_OK


def _run_protocol_list(args: argparse.Namespace) -> int:
    from nios.protocols import list_protocols  # noqa: PLC0415

    protocols = list_protocols()
    if args.json:
        _print_json(
            [
                {
                    "protocol_id": p.protocol_id,
                    "name": p.name,
                    "target_band": list(p.target_band),
                    "target_channels": list(p.target_channels),
                    "session_duration_seconds": p.session_duration_seconds,
                }
                for p in protocols
            ]
        )
    else:
        for p in protocols:
            print(f"{p.protocol_id}: {p.name} ({p.session_duration_seconds:.0f}s)")
    return EXIT_OK


def _run_protocol_run(args: argparse.Namespace) -> int:
    from nios.protocols import ProtocolEngine  # noqa: PLC0415

    engine = ProtocolEngine(args.id)
    if args.duration is not None:
        engine.protocol.session_duration_seconds = float(args.duration)
    engine.start()
    # Run a single step with a synthetic zero window to demonstrate.
    import numpy as np  # noqa: PLC0415

    channels = engine.channels
    samples = int(engine.sampling_rate * 1.0)
    window = np.zeros((len(channels), samples), dtype=float)
    result = engine.step(window)
    if args.json:
        _print_json(result)
    else:
        print(f"Protocol {args.id}: {result}")
    return EXIT_OK


def _run_import_bids(args: argparse.Namespace) -> int:
    from nios.interop import import_external_bids  # noqa: PLC0415

    rec = import_external_bids(args.dir, subject=args.subject, session=args.session, task=args.task)
    payload = {
        "session_id": rec.session_id,
        "sampling_rate": rec.sampling_rate,
        "frames": len(rec.frames),
        "channels": rec.metadata.get("channels", []),
    }
    if args.json:
        print(json.dumps(payload, ensure_ascii=False))
    else:
        print(f"{rec.session_id}: {len(rec.frames)} frames, {rec.sampling_rate} Hz")
    return EXIT_OK


def _run_grammar_list(args: argparse.Namespace) -> int:
    from nios.grammar import PRESET_RULES  # noqa: PLC0415

    rules = PRESET_RULES
    if args.json:
        _print_json(
            [
                {
                    "name": r.name,
                    "pattern": r.pattern,
                    "action": r.action,
                    "window_seconds": r.window_seconds,
                }
                for r in rules
            ]
        )
    else:
        for r in rules:
            print(f"{r.name}: {r.pattern} -> {r.action} ({r.window_seconds}s)")
    return EXIT_OK


def _run_agent_run(args: argparse.Namespace) -> int:
    from nios.agentic.runner import run_agent  # noqa: PLC0415

    try:
        run = run_agent(
            args.task,
            adapter=args.adapter,
            endpoint=args.endpoint,
            dry_run=bool(args.dry_run),
            consent=args.consent,
            user_id=args.user_id,
            source="cli",
            fusion=bool(getattr(args, "fusion", False)),
        )
    except (OSError, ValueError) as exc:
        return _fail(f"agent run failed: {exc}")
    payload = run.to_dict()
    if args.json:
        _print_json(payload)
    else:
        mode = "dry-run" if run.dry_run else "execute"
        print(f"NIOS agent ({mode}) - adapter={run.adapter_id} outcome={run.outcome}")
        print(
            f"  task: {run.intent} -> {run.template} "
            f"(method={run.intent_method}, slm={run.slm_intent} "
            f"{run.slm_confidence:.2f})"
        )
        if run.plan_hash:
            print(f"  plan_hash: {run.plan_hash}")
        fused = run.metadata.get("fused_intent")
        if isinstance(fused, dict):
            print(
                f"  fused_intent: {fused.get('fused_intent')} "
                f"status={fused.get('status')} "
                f"rule={fused.get('arbitration_rule')} "
                f"conf={fused.get('multimodal_confidence')}"
            )
        for step in run.steps:
            decision = (
                "ALLOW" if step["allowed"] else f"BLOCK({step['reason']})"
            )
            print(
                f"  [{step['status']}] {step['step_id']}: {step['action']} "
                f"tier={step['tier']} {decision}"
            )
        for block in run.blocks:
            print(f"  blocked: {block['step_id']} ({block['reason']})")
        for item in run.rollback:
            print(
                f"  rollback: {item['step_id']} ok={item['rollback_ok']}"
            )
        print(f"  events: {len(run.events)}")
        print(f"  answer: {run.answer}")
    ok_outcome = run.outcome in {"dry_run", "completed"}
    ok = run.validated and ok_outcome and not run.blocks
    return EXIT_OK if ok else EXIT_FAILURE


def _run_grammar_test(args: argparse.Namespace) -> int:
    from nios.grammar import NeuralGrammar  # noqa: PLC0415

    g = NeuralGrammar()
    pattern = list(args.pattern)
    result = g.test_pattern(pattern)
    if args.json:
        _print_json({"pattern": pattern, "is_rule": result})
    else:
        print(f"pattern {pattern}: {'rule' if result else 'not a rule'}")
    return EXIT_OK


_HANDLERS: dict[str, Callable[[argparse.Namespace], int]] = {
    "doctor": _run_doctor,
    "benchmark": _run_benchmark,
    "replay": _run_replay,
    "serve": _run_serve,
    "devices": _run_devices,
    "export-bids": _run_export_bids,
    "import-bids": _run_import_bids,
    "sdk-gen": _run_sdk_gen,
    "agent": _run_agent_run,
}


def main(argv: Sequence[str] | None = None) -> int:  # noqa: PLR0911
    """Parse arguments, dispatch and return the process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.init:
        for directory in INIT_DIRECTORIES:
            Path(directory).mkdir(parents=True, exist_ok=True)
        print(f"NIOS v{__version__} initialized.")
        return EXIT_OK

    if args.command is None:
        parser.print_help()
        return EXIT_OK

    if args.command == "app":
        if args.app_command == "init":
            return _run_app_init(args)
        return _run_app_validate(args)
    if args.command == "audit":
        return _run_audit_verify(args)
    if args.command == "protocol":
        if args.protocol_command == "list":
            return _run_protocol_list(args)
        return _run_protocol_run(args)
    if args.command == "grammar":
        if args.grammar_command == "list":
            return _run_grammar_list(args)
        return _run_grammar_test(args)
    if (
        args.command == "benchmark"
        and getattr(args, "benchmark_command", None) == "chaos"
    ):
        return _run_benchmark_chaos(args)
    if (
        args.command == "benchmark"
        and getattr(args, "benchmark_command", None) == "fitts"
    ):
        return _run_benchmark_fitts(args)
    return _HANDLERS[args.command](args)


if __name__ == "__main__":
    raise SystemExit(main())
