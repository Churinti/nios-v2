# Plano v2.23.0 — Property-Based Testing & Fuzzing Generativo

Contrato: `docs/specs/PROPERTY_TESTING_CONTRACT_v2.md`.
Status: implementado localmente; release pendente de autorização explícita.

## Frentes

1. **Infraestrutura**
   - [x] `hypothesis>=6.100.0,<7.0.0` no extra `dev` do `pyproject.toml`.
   - [x] Per-file-ignores de ruff para os três arquivos de teste.
2. **Fuzzer agêntico** — `tests/test_property_agentic.py`
   - [x] Planos aleatórios: DAGs, ciclos, nós duplicados, dependências
         inválidas, timeouts especiais, payloads malformados, tier 4
         falsificado.
   - [x] Totalidade e fail-closed de `validate_plan`, ciclo/duplicata,
         `AgenticCore.submit` (spy de handlers, tier 4 nunca executa,
         auditoria íntegra).
   - [x] Parser externo (`ExternalAgentAdapter`) total e fail-closed.
3. **Fuzzer de stream** — `tests/test_property_stream.py`
   - [x] Chunks fora de ordem, resets de sequência, silêncio, erros de
         leitura, timestamps não finitos e saltos gigantescos, NaN/Inf nas
         amostras.
   - [x] Contadores, buffer, eventos, janela sem costura de lacuna.
   - [x] `DegradationController` preserva I3/I4/I5.
4. **Fuzzer de fusão** — `tests/test_property_fusion.py`
   - [x] Domínio da saída, confiança finita em [0, 1], F1, F3, F4, F5,
         F6/F8 e F7.
   - [x] Correções mínimas: `_clip` trata `NaN` como `0.0`;
         `ResilientStream` trata timestamp não finito como lacuna
         `timestamp_invalid` e limita `samples_lost`.
5. **Documentação e release**
   - [x] `CHANGELOG.md`, `ROADMAP.md` e `IMPLEMENTATION_ROADMAP_v2.md`.
   - [x] Contagem de testes e versão nos READMEs.
   - [ ] Bump para `2.23.0`, commit de release, tag/push/GitHub Release —
         somente com autorização explícita.

## Fora de escopo

Hardware físico, rede, `sleep` real, prova formal, teste de mutação,
fuzzing de longa duração, CLI/relatório dedicado e mudanças de invariantes.
