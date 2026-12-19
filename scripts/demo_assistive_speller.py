"""Demo assistivo: soletrador mind_speller com metricas (Bloco 3: Expansao).

Uso (na raiz do projeto, com PYTHONPATH=src):

    PYTHONPATH=src python scripts/demo_assistive_speller.py

Simula uma sessao de soletracao assistida usando o app mind_speller sobre um
stream LSL sintetico, e imprime metricas finais (caracteres selecionados,
acertos, taxa de acerto, ITR).
"""

from __future__ import annotations

import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import nios.drivers.lsl as lsl_mod  # noqa: E402

from nios.drivers.lsl import LSLMockOutlet, LSLReceiver, make_mock_pylsl  # noqa: E402

mock_outlet = LSLMockOutlet(
    n_channels=7, sample_rate=250.0, chunk_size=10, n_samples=2000, loop=True, seed=7
)
lsl_mod.pylsl = mock_outlet.as_pylsl_mock()

from nios.marketplace.builtin_apps import get_builtin_app  # noqa: E402
from nios.types import CognitivePacket, CognitiveDomain, ConsentLevel  # noqa: E402

STEPS = 20
WINDOW = 64
TARGET_TEXT = "ABCD"


def main() -> None:
    receiver = LSLReceiver(stream_name=mock_outlet.stream_name, timeout=2.0)
    if not receiver.connect():
        print("Falha ao conectar ao stream LSL mock.")
        return
    print(f"Conectado: {receiver.get_channel_count()} canais @ {receiver.get_sample_rate()} Hz")

    app = get_builtin_app("mind_speller")
    position = 0
    selected_chars: list[str] = []
    hits = 0
    started = time.perf_counter()

    for step in range(1, STEPS + 1):
        window = receiver.read_window(WINDOW, timeout=2.0)
        if not window:
            print("Sem dados do stream.")
            break
        # Simula intencao ciclica entre as 4 classes.
        intents = ["right_hand", "right_hand", "feet", "tongue"]
        intent = intents[(step - 1) % len(intents)]
        select = step % 5 == 0
        packet = CognitivePacket(
            intent=intent,
            domain=CognitiveDomain.LANGUAGE,
            consent_level=ConsentLevel.READ_ONLY,
            context={"intent": intent, "position": position, "select": "yes" if select else "no"},
        )
        response = app.handle(packet, user_id="demo")
        try:
            payload = json.loads(response["content"])
        except Exception:
            payload = {}
        position = payload.get("position", position)
        char = payload.get("char", "?")
        if select and not payload.get("blocked", False):
            selected_chars.append(char)
            if char == TARGET_TEXT[min(len(selected_chars) - 1, len(TARGET_TEXT) - 1)]:
                hits += 1
        print(
            f"passo {step:02d} | intent={intent:10s} select={str(select):5s} "
            f"char={char} pos={position} blocked={payload.get('blocked', False)}"
        )
        time.sleep(0.05)

    elapsed = time.perf_counter() - started
    total = len(selected_chars)
    accuracy = (hits / total * 100.0) if total else 0.0
    # ITR simplificado (bits/min) assumindo 4 classes.
    import math

    if total and accuracy / 100.0 > 0.25:
        p = accuracy / 100.0
        bits = math.log2(4) + p * math.log2(p) + (1 - p) * math.log2((1 - p) / 3)
        itr = bits * (60.0 / (elapsed / max(total, 1)))
    else:
        itr = 0.0

    print("\nMetricas finais:")
    print(f"  selecionados={total} acertos={hits} taxa_acerto={accuracy:.1f}%")
    print(f"  texto_alvo={TARGET_TEXT} selecionado={''.join(selected_chars)}")
    print(f"  tempo={elapsed:.2f}s ITR~={itr:.2f} bits/min")
    receiver.disconnect()


if __name__ == "__main__":
    main()
