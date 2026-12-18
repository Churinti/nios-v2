# NIOS v2 — Quickstart

Teste o NIOS em 2 minutos, sem instalar Python.

## Caminho rápido (Docker)

```bash
docker pull ghcr.io/churinti/nios-v2:edge
docker run --rm -p 8765:8765 ghcr.io/churinti/nios-v2:edge nios serve --host 0.0.0.0 --port 8765
```

Abra http://localhost:8765 no navegador. O container roda o perfil edge (sem Streamlit/MNE/MOABB) e serve o Neural Bridge.

## Caminho local (Python)

```bash
git clone https://github.com/Churinti/nios-v2.git
cd nios-v2
pip install -e ".[dev]"
PYTHONPATH=src python scripts/demo_meta_bci.py
```

O demo executa o ciclo completo: stream LSL sintético → Meta-Escalonador → Center-Out, sem hardware.

## Verificar a instalação

```bash
PYTHONPATH=src python scripts/quality_gate.py
```

Resultado esperado: `result: ok`.

## Links

- Release v2.13.0: https://github.com/Churinti/nios-v2/releases/tag/v2.13.0
- Demo E2E: `scripts/demo_meta_bci.py`
- Dashboard: `dashboard.py` (Streamlit, perfil completo)