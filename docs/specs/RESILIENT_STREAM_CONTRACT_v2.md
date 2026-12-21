# NIOS v2.15 — Contrato do Stream Resiliente (Fase 3)

| Campo | Valor |
|-------|-------|
| **Status** | Implementado na Fase 3 (2026-12-20) com testes em `tests/test_resilient_stream.py` |
| **Data** | 2026-12-20 |
| **Versão alvo** | v2.15.0 |
| **Relacionados** | `BCI_DRIVERS_CONTRACT_v2.md`, `HARDWARE_INTEGRATION_CONTRACT_v2.md`, `IMPLEMENTATION_ROADMAP_v2.md` (frente 6) |

## 1. Objetivo e nomenclatura

Entregar um **stream resiliente** (ou **tolerante a falhas**) em volta dos drivers
de leitura. O termo "tempo real" fica proibido até existir medição de latência
que o sustente. Sem hardware físico, toda a validação usa o driver simulado e o
loopback LSL mock.

## 2. Local e forma

- Wrapper **síncrono** em `src/nios/drivers/resilient.py`, em volta de qualquer
  driver com interface de leitura (`LSLReceiver`, simulado, OpenBCI).
- Apenas `stdlib` e `numpy`.
- Coexiste com o `SignalHarmonizer` (roteamento 64→7 canais) e com a troca de
  driver ao vivo do dashboard. Os dois caminhos têm teste de regressão
  obrigatório.

## 3. Componentes e regras

### 3.1 Buffer circular limitado

- Capacidade fixa em chunks; cada chunk tem sequência monotônica e timestamp.
- Política de overrun explícita: **drop-oldest** (dado fresco importa), com
  contador e evento.
- O stream nunca une dados separados por uma lacuna.

### 3.2 Lacunas

- Descontinuidade de sequência ou salto de timestamp acima do limiar gera
  evento `gap` com estimativa de amostras perdidas.

### 3.3 Janela inválida

- Janela que cruza uma lacuna é descartada com sinal explícito
  (`invalid_window`). Nunca é decodificada nem costurada.
- Mesma filosofia de `dropped_deadline`: ausência de dado válido vira resultado
  explícito, não ruído decodificado.

### 3.4 Reconexão

- Backoff exponencial com jitter, `max_attempts` e `max_elapsed_s`.
- Estados: `CONNECTED → DEGRADED → RECONNECTING → FAILED`.
- `FAILED` é erro explícito (fail-closed); não há reconexão infinita.
- Após reconectar, o buffer é marcado descontínuo e os dados antigos são
  descartados.

### 3.5 Watchdog

- Silêncio acima de aproximadamente 5× o período esperado de chunk dispara
  reconexão.

### 3.6 Saúde e eventos

- `StreamHealth` (dataclass): `gaps`, `overruns`, `samples_lost`,
  `reconnections`, `uptime`, entre outros contadores.
- `status()` expõe a saúde para o dashboard.
- Eventos são gravados em `SessionRecording.metadata`, no mesmo padrão de
  `agentic_trajectory`.
- Gancho futuro: lacunas do stream devem alimentar a política de degradação do
  `LatencyProfiler`. Isso é integração posterior, não desta fase.

### 3.7 Mock determinístico

- Injeção de falhas com `seed`: perda a cada N chunks, burst loss, atraso,
  desconexão em tempo `t` e falha permanente.
- Reutiliza o loopback LSL existente.

## 4. Contratos executáveis (implementação)

Cerca de 12 testes mínimos:

1. gap por sequência;
2. gap por timestamp;
3. janela inválida não é decodificada;
4. overrun com contadores exatos;
5. reconexão dentro do orçamento;
6. esgotamento do orçamento → `FAILED`;
7. watchdog dispara reconexão;
8. descarte de dados antigos após reconexão;
9. contadores de saúde após sequência mista de falhas;
10. determinismo por `seed`;
11. regressão do loopback LSL sem falhas;
12. troca de driver ao vivo.

## 5. Fora do escopo da Fase 3

- Aquisição de hardware físico (OpenBCI/LSL real).
- Decodificação de ErrP ou qualquer alegação de "tempo real".
- Integração com `LatencyProfiler` (gancho futuro).
- Execução assíncrona.

## 6. Implementação (2026-12-20)

- `src/nios/drivers/resilient.py`: `ResilientStream` (subclasse de
  `BaseBCIDriver`, funciona como `s.bci` no dashboard), `StreamState`,
  `StreamChunk`, `StreamWindow`, `StreamEvent`, `StreamHealth`,
  `StreamFailedError`, `RawChunk` e `FaultyStreamSource`.
- Exportados em `nios.drivers`.
- Buffer: `deque` limitado por `buffer_chunks`; ao encher, o chunk mais antigo
  sai (drop-oldest), `overruns` conta chunks descartados e `samples_lost` soma
  amostras de lacunas e de overrun.
- Lacunas: sequência salta (ou reinicia sem reconexão) ou timestamp passa de
  `gap_threshold_s` (padrão `1,5 × período`); o chunk seguinte fica com
  `gap_before=True` e o evento `gap` traz a estimativa.
- Janela: `read_window(n)` devolve `StreamWindow(valid=False,
  reason="invalid_window")` quando a seleção cruza lacuna; os chunks antigos são
  descartados e os posteriores continuam utilizáveis. Dados insuficientes
  devolvem `reason="insufficient_data"`.
- Reconexão: `max_attempts` + `max_elapsed_s`; backoff exponencial com jitter
  semeado (`rng_seed`); `FAILED` levanta `StreamFailedError` em toda leitura
  seguinte. Reconexão limpa o buffer, marca o primeiro chunk com
  `gap_before=True` e registra `discontinuities`.
- Watchdog: silêncio acima de `watchdog_timeout_s` (ou
  `watchdog_periods × chunk_size / taxa`) dispara evento `watchdog` e reconexão.
- Eventos e saúde: `status()` devolve `StreamHealth`; quando há
  `SessionRecorder`, eventos vão para `metadata["stream_events"]` e a saúde para
  `metadata["stream_health"]`. Nenhum evento usa o termo "tempo real".
- `FaultyStreamSource` reutiliza o gerador do `LSLMockOutlet` e injeta perda a
  cada N chunks, burst loss, atraso, desconexão, falha permanente e salto de
  timestamp, com `seed` para determinismo.

## 7. Critérios de aceite

- Gate completo verde: `pytest`, cobertura ≥ 93%, `ruff`, `mypy --strict`.
- `CHANGELOG.md` em `## [Não lançado]`, sem bump de versão.
- Frente 6 do roadmap atualizada.
- Este contrato referenciado no código e nos testes.
