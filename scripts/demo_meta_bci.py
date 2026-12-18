"""Demo guiada: stream LSL sintetico + Meta-Escalonador + Center-Out.

Uso (na raiz do projeto, com PYTHONPATH=src):

    PYTHONPATH=src python scripts/demo_meta_bci.py

O script sobe um stream LSL sintetico (LSLMockOutlet), le janelas, arbitra
entre tres decodificadores e move o cursor do Center-Out. Imprime um quadro
por passo para gravacao de GIF/video.
"""

from __future__ import annotations

import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

# Injeta o mock de pylsl antes de importar o receiver.
import nios.drivers.lsl as lsl_mod  # noqa: E402

from nios.drivers.lsl import LSLMockOutlet, LSLReceiver, make_mock_pylsl  # noqa: E402

mock_outlet = LSLMockOutlet(
    n_channels=7, sample_rate=250.0, chunk_size=10, n_samples=2000, loop=True, seed=42
)
lsl_mod.pylsl = mock_outlet.as_pylsl_mock()

from nios.kernel.meta_scheduler import (  # noqa: E402
    ArbitrationPolicy,
    MetaDecoderScheduler,
)
from nios.neurofeedback import CenterOutTask  # noqa: E402

STEPS = 12
WINDOW = 64


def motor_handler(context, **_kwargs):
    return {"intent": "right_hand", "confidence": 0.72, "latency_ms": 35.0}


def ssvep_handler(context, **_kwargs):
    return {"intent": "left_hand", "confidence": 0.61, "latency_ms": 22.0}


def language_handler(context, **_kwargs):
    return {"intent": "rest", "confidence": 0.55, "latency_ms": 18.0}


def main() -> None:
    receiver = LSLReceiver(stream_name=mock_outlet.stream_name, timeout=2.0)
    if not receiver.connect():
        print("Falha ao conectar ao stream LSL mock.")
        return
    print(f"Conectado: {receiver.get_channel_count()} canais @ {receiver.get_sample_rate()} Hz")

    scheduler = MetaDecoderScheduler(
        policy=ArbitrationPolicy.WINNER_TAKE_ALL,
        latency_budget_ms=100.0,
    )
    scheduler.register("motor_imagery", motor_handler, expected_latency_ms=35.0, weight=1.0)
    scheduler.register("ssvep", ssvep_handler, expected_latency_ms=22.0, weight=0.9)
    scheduler.register("language", language_handler, expected_latency_ms=18.0, weight=0.8)

    task = CenterOutTask(step_size=0.2, target_radius=0.25, seed=7)
    label = task.start_trial()
    print(f"Alvo inicial: {label} -> {task.target}")

    for step in range(1, STEPS + 1):
        window = receiver.read_window(WINDOW, timeout=2.0)
        if not window:
            print("Sem dados do stream.")
            break
        # Passa o ultimo sinal como contexto.
        context = window[-1]
        result = scheduler.arbitrate(context, consent="full")
        intent = result.intent or "idle_observe"
        status = task.update(intent=intent)
        print(
            f"passo {step:02d} | vencedor={result.winner:16s} intent={intent:12s} "
            f"conf={result.confidence:.2f} scores={ {k: round(v, 2) for k, v in result.scores.items()} } "
            f"cursor=({status['cursor'][0]:+.2f},{status['cursor'][1]:+.2f}) "
            f"alvo={status['target_label']} hit={status['hit']}"
        )
        time.sleep(0.05)

    m = task.metrics
    print("\nMetricas finais:")
    print(f"  trials={m.trials} hits={m.hits} hit_rate={m.hit_rate:.1f}% "
          f"path_efficiency={m.path_efficiency:.2f} ITR={m.itr_bits_per_min:.2f} bits/min")
    print(f"  arbitragens={scheduler.metrics()['arbitrations']}")
    receiver.disconnect()


if __name__ == "__main__":
    main()
