# NIOS v2.17 — Contrato de Exportação e Interoperabilidade BIDS-EEG / EDF+ (Frente 9)

| Campo | Valor |
|-------|-------|
| **Status** | Aprovado — em implementação (testes em vermelho primeiro) |
| **Data** | 2026-12-22 |
| **Versão alvo** | v2.17.0 |
| **Versão atual** | 2.16.0 (sem bump até a etapa de release da v2.17.0) |
| **Relacionados** | `V2_17_PLAN.md`, `HARDWARE_PROFILES_MAPPING_CONTRACT_v2.md`, `RESILIENT_STREAM_CONTRACT_v2.md`, `STREAM_DEGRADATION_EXPLAINABILITY_CONTRACT_v2.md`, `SECURITY_FIREWALL_CONTRACT_v2.md` |
| **Base existente** | `src/nios/interop.py` (v2.8), `src/nios/flight_recorder.py`, `src/nios/security/audit_chain.py`, `src/nios/hardware_profiles.py`, `src/nios/drivers/resilient.py`, `src/nios/execution_degradation.py` |

## 1. Objetivo e princípios

Entregar exportação BIDS-EEG válida com escritor EDF+ puro em Python, leitura
de volta sem perda de metadados e manifesto de custódia criptográfica no
sidecar. A Frente 9 fecha a interoperabilidade clínica/científica do Flight
Recorder sem rede, sem hardware físico e sem dependência nova obrigatória.

Princípios:

- **EDF+ primeiro.** O formato padrão passa a ser `.edf` (EDF+C contínuo;
  EDF+D opcional). O formato legado `.npy` continua aceito por escolha
  explícita e na leitura.
- **Sem dependência nova obrigatória.** O escritor e o leitor EDF+ são puro
  Python. MNE continua opcional e só para formatos externos (`.fif`, `.vhdr`,
  `.set`).
- **Fail-closed.** Dado não finito, rótulo inválido, timestamp fora da sessão,
  hash malformado ou cadeia de auditoria corrompida são erros explícitos
  (`InteropError` com código estável). Nunca há preenchimento silencioso com
  zeros.
- **Sem invenção de custódia.** Campo ausente na origem vira `null` e
  `provenance_complete=false`; hash nunca é fabricado.
- **Hardware não validado.** `hardware_validated` e `disclaimer` dos perfis
  são copiados literalmente ao sidecar e às tabelas; não há alegação de
  validação em bancada física nem de certificação médica.
- **Determinismo.** Mesma `SessionRecording` + mesmo relógio de cabeçalho +
  mesmo audit log → arquivos byte a byte idênticos. Nenhum `time.time()` no
  escritor.
- **Contrato antes do código; testes em vermelho antes da implementação.**

## 2. Fora de escopo

- Upload ou download de repositórios (OpenNeuro, DANDI, etc.) e rede.
- Validação oficial pelo `bids-validator` externo (o CI usa validador interno
  determinístico).
- Formatos de saída `.fif`/`.vhdr` (apenas leitura externa já existente).
- Conversão de unidades além de µV, filtros não fornecidos pela sessão e
  remontagem de canais.
- Alegação de conformidade clínica ou certificação médica.

## 3. Base atual e ponto de partida

Já existem em `src/nios/interop.py`:

- `export_bids_session(...)` grava `.npy`, `_eeg.json`, `_channels.tsv`,
  `_events.tsv`, `_events.json`, `dataset_description.json` e
  `participants.tsv`.
- `load_bids_session(...)` lê `.npy`/`.npz` e reconstrói `SessionRecording`.
- `import_external_bids(...)` lê `.edf`/`.fif`/`.vhdr`/`.set` via MNE
  (opcional).

Lacunas que esta frente fecha:

1. Escritor EDF+ nativo com quantização int16 e anotações EDF+.
2. Tratamento explícito de NaN/Inf/saturação.
3. Normalização/validação de rótulos (16 ASCII no EDF+, 61 no BIDS).
4. Lacunas do `ResilientStream`, transições de degradação e intenções como
   anotações EDF+ e linhas em `_events.tsv`.
5. `_electrodes.tsv` e `_coordsystem.json` com posições 10-20 canônicas.
6. Sidecar de custódia (`nios_version`, hashes, audit root e resumo,
   `headset_profile`).
7. Leitura EDF+ sem MNE, com round-trip de `SessionRecording`.

## 4. Entrada: compatibilidade com `SessionRecording`

### 4.1 Campos usados

| Origem | Campos | Uso |
|--------|--------|-----|
| `SessionRecording` | `session_id`, `sampling_rate`, `started_at`, `ended_at` | Cabeçalho EDF+, onset das anotações, sidecar |
| `SessionRecording.frames` | `timestamp`, `channels`, `intent`, `confidence`, `artifact_gate`, `metadata` | Amostras EEG, eventos e reconstrução |
| `SessionRecording.metadata` | `stream_events`, `degradation_events`, `degradation_health`, `stream_health`, `channels`, `headset_profile`, `model_artifact_hash_sha256`, `ea_profile_hash_sha256`, `audit_log_summary` | Anotações, tabelas e custódia |

Regras:

- A sessão deve ter ao menos 1 frame, largura de canal > 0 e constante em
  todos os frames; caso contrário `InteropError` (`empty_recording`,
  `inconsistent_channels`).
- `sampling_rate` deve ser finito e > 0 (`invalid_sampling_rate`).
- Os valores de `frame.channels` são tratados como µV (escala BIDS/EDF+).
  Nenhuma conversão implícita de unidade é feita na exportação.
- Os frames são amostras na ordem da sessão. O índice de amostra é
  `i = round((frame.timestamp - recording.started_at) * sampling_rate)`.
- O grid EDF+ é uniforme. Se a diferença entre o timestamp do frame e o
  instante nominal `started_at + i / sampling_rate` exceder
  `0.5 / sampling_rate` (meia amostra), a exportação falha com
  `InteropError("non_uniform_timestamps")`. Timestamps não estritamente
  crescentes também falham (`non_monotonic_timestamps`).
- O onset relativo de qualquer evento é `timestamp - recording.started_at`.
  Se o evento trouxer `payload["onset_s"]`, esse valor tem precedência.
  Onset negativo além de `-0.5 / sampling_rate` ou maior que a duração da
  sessão + tolerância gera `event_timestamp_out_of_range`. Não há clamping
  silencioso.
- A integração do gravador deve gravar `onset_s` nos eventos de stream e de
  degradação quando o relógio de origem for monotônico; sem isso, o exportador
  usa `timestamp - started_at` e pode recusar o evento (fail-closed).

### 4.2 Perfis de montagem

- `headset_profile` no metadata pode ser um `HeadsetProfile`, um `dict` (formato
  `to_dict()`) ou `profile_id` conhecido em `HEADSET_PROFILES`.
- Nome do perfil ausente/desconhecido: canais são nomeados `EEG001…` na ordem
  dos frames e o sidecar registra `"NiosHeadsetProfile": null` com
  `"NiosWarnings": ["headset_profile_missing"]`. Não há bloqueio por ausência
  de perfil; há registro explícito.

## 5. Escritor EDF+

### 5.1 Modos e estrutura

- `edf_mode="continuous"` (padrão) grava **EDF+C**: um bloco de dados
  contínuo com anotações EDF+ acopladas.
- `edf_mode="discontinuous"` grava **EDF+D** apenas quando a sessão declarar
  `metadata["edf_segments"]` (lista de `{start_s, end_s}` relativa a
  `started_at`, ordenada e sem sobreposição). Sem segmentos válidos:
  `InteropError("missing_edf_segments")`.
- Cabeçalho EDF de 256 bytes, um sinal por canal + canal de anotações
  `EDF Annotations` (16 bytes). Registros de dados de tamanho fixo
  (`record_duration_s`, padrão `1.0`, amostras por registro =
  `round(record_duration_s * sampling_rate)`), com padding apenas no último
  registro. O padding não é amostra da sessão e é ignorado na leitura.
- Campos de cabeçalho são ASCII e preenchidos com espaços. Campos não usados
  seguem o padrão EDF+ (ex.: `reserved`). O cabeçalho usa:
  - `patient_id`: `X nios_<session_id>` (sem espaços no id da sessão).
  - `recording_id`: `Startdate <DD-MMM-YYYY> nios_<session_id>`.
  - `startdate`/`starttime`: derivados de `recorded_at` UTC (ver 5.6).
  - `header_bytes = 256 + 256 * n_signals`.
- O número de sinais é `len(channels) + 1` (o canal de anotações é sempre
  escrito, mesmo sem anotações).
- Nomes de canais vêm de `recording.metadata["channels"]` ou do perfil de
  montagem, na ordem dos frames; divergência de tamanho gera
  `InteropError("channel_count_mismatch")`.

### 5.2 Quantização int16

Por canal `c`, com `digital_min = -32768` e `digital_max = 32767`:

1. Considere apenas amostras finitas do canal. Se não houver amostras finitas,
   ver 5.3.
2. `physical_min = min(finite)` e `physical_max = max(finite)`, em µV.
3. Se `physical_min == physical_max` (sinal constante/zerado), use
   `gain = 1.0` e `offset = physical_min` (sem divisão por zero),
   `physical_min == physical_max` no cabeçalho e dígito `0` em todas as
   amostras; a leitura devolve `physical_min` exato.
4. Caso contrário, `s = (physical_max - physical_min) /
   (digital_max - digital_min)` (µV por dígito).
5. Para cada amostra finita `x`:
   `d = round_half_away_from_zero((x - physical_min) / s) + digital_min`,
   limitado a `[digital_min, digital_max]`; o valor inteiro é gravado como
   `int16` little-endian.
6. O ganho por canal é `gain = (physical_max - physical_min) /
   (digital_max - digital_min)`, e `offset = physical_min`.
   O erro máximo teórico é `s / 2` (meio LSB).
7. No cabeçalho EDF+: `physical_min`, `physical_max`, `digital_min`,
   `digital_max` com 8 caracteres e precisão suficiente para não perder o
   span (notação científica quando necessário). Se o span físico não couber
   com a precisão do campo, a exportação falha com
   `InteropError("edf_header_precision")` em vez de truncar em silêncio.

O erro de quantização medido no round-trip (`|x_original - x_lido|`) deve ser
menor ou igual a `s / 2 + 1e-9` em todas as amostras finitas, por canal.
O sidecar registra esse bloco de quantização (seção 7.2).

### 5.3 NaN, Inf e saturação

- `non_finite="reject"` (padrão): qualquer NaN ou ±Inf em qualquer canal gera
  `InteropError("non_finite_sample")` com o índice do frame e do canal no
  texto do erro. Nada é gravado.
- `non_finite="annotate"` (explícito): cada frame com NaN/Inf é quantizado
  como `digital_min`, o valor original nunca vira amostra válida, e cada
  intervalo contínuo por canal recebe uma anotação
  `nios_non_finite` com onset/duration exatos e payload
  `{"channel": "<nome>", "count": <n>}`. O sidecar registra
  `non_finite_samples` por canal e `warnings` inclui `non_finite_annotated`.
  A leitura devolve o valor do dígito (não NaN) e as anotações; o round-trip
  compara apenas amostras originalmente finitas.
- Saturação de amplitude com `physical_range="auto"` (padrão): o range cobre
  o mínimo/máximo finito, sem saturação.
- Com `physical_range="fixed"` e `physical_bounds` por canal (ou global),
  amostras fora de `[physical_min, physical_max]` são limitadas aos trilhos
  digitais e cada intervalo contínuo saturado por canal recebe anotação
  `nios_saturation` com `{"channel": "<nome>", "edge": "min"|"max", "count": <n>}`.
  Os contadores vão para o sidecar e `warnings` inclui `saturation_annotated`.
  O round-trip garante erro ≤ `s / 2` apenas para amostras dentro do range.

### 5.4 Rótulos e nomes

- **Rótulo EDF+ (sinal e canal de anotações):** ASCII imprimível (`0x20`–
  `0x7E`), sem espaços nas bordas, máximo **16 bytes**; o canal de anotações
  usa exatamente `EDF Annotations`. O rótulo do sinal é o nome do canal
  normalizado: espaços viram `_`, caracteres fora de ASCII imprimível são
  rejeitados (`invalid_channel_label`), nunca transliterados.
- **Nome BIDS (`channels.tsv`, `electrodes.tsv`, eventos):** máximo **61
  caracteres**, sem tabs/quebras de linha, único (comparação sem diferenciar
  maiúsculas/minúsculas). Nome maior que 61 ou com caractere de controle gera
  `InteropError("channel_name_too_long")` / `invalid_channel_name`.
- Se dois nomes distintos colidirem após a normalização EDF+ (ou após o corte
  para 16 bytes), a exportação falha com
  `InteropError("channel_label_collision")`; não há truncamento silencioso
  nem sufixo automático.
- Os nomes em `channels.tsv` e `electrodes.tsv` são iguais entre si e iguais ao
  nome BIDS. O rótulo EDF+ pode ser mais curto que o nome BIDS somente se o
  EDF+ couber em 16 bytes; caso contrário vale o limite de 16 e a colisão é
  verificada. O mapeamento `edf_label -> bids_name` fica no sidecar
  (`NiosChannelLabels`).

### 5.5 Anotações EDF+ e eventos

O canal `EDF Annotations` carrega TALs no formato EDF+ (`+onset`, `\x15`,
`duration`, `\x14`, texto, `\x00`) com timestamps relativos ao início da
sessão (`started_at`). Cada anotação tem duração mínima `1 / sampling_rate`
quando não houver duração explícita.

Fontes e códigos estáveis:

| Origem | Código da anotação | Payload mínimo |
|--------|--------------------|----------------|
| `frame.intent` (frame a frame) | `nios_intent` | `intent=<valor>; confidence=<f>; artifact_gate=<0|1>` |
| `stream_events` `gap` | `nios_gap` | `samples_lost=<n>; reason=<texto>` |
| `stream_events` `invalid_window` | `nios_invalid_window` | `samples_lost=<n>` |
| `stream_events` `overrun` | `nios_overrun` | `dropped_samples=<n>` |
| `stream_events` `degraded` | `nios_degraded` | `reason=<texto>` |
| `stream_events` `reconnecting` | `nios_reconnecting` | `reason=<texto>` |
| `stream_events` `reconnected` | `nios_reconnected` | `reason=<texto>; attempts=<n>` |
| `stream_events` `watchdog` | `nios_watchdog` | `silence_s=<f>` |
| `stream_events` `failed` | `nios_failed` | `reason=<texto>; attempts=<n>` |
| `degradation_events` `degradation_transition` | `nios_degradation_transition` | `from=<estado>; to=<estado>; reason=<texto>` |

Regras:

- A duração de um evento de stream/degradacao é `0` segundos (instante) e o
  onset é o relativo exato do evento; a duração de `nios_gap` cobre
  `samples_lost / sampling_rate` quando `samples_lost > 0`.
- Texto de anotação não pode conter `\x00`, `\x14` ou `\x15`; esses bytes
  geram `InteropError("invalid_annotation_text")`.
- Anotações são ordenadas por `(onset, código, ordem de origem)` para saída
  determinística. O mesmo evento não é duplicado se aparecer em
  `stream_events` e em `degradation_events` com a mesma origem? Não: as duas
  fontes são independentes e ambas são preservadas; o código distingue.
- **Nunca há preenchimento de lacuna com zeros.** O sinal EDF+ só contém
  amostras registradas nos frames; lacuna é representada apenas por anotação
  e pela linha correspondente em `_events.tsv`.
- Intenções também viram linhas de evento em `_events.tsv` (seção 6).

### 5.6 Determinismo do cabeçalho

- `recorded_at` (parâmetro opcional, ISO 8601 com fuso ou `datetime` UTC)
  define `startdate` e `starttime` do EDF+. Se ausente, usa
  `recording.started_at` convertido para UTC. Se `SOURCE_DATE_EPOCH` estiver
  definido e `recorded_at` não for informado, usa `SOURCE_DATE_EPOCH`.
- Para o mesmo `recording`, `recorded_at` e `audit_log`, os bytes do `.edf`,
  dos JSON e dos TSV são idênticos (sem ordem de dicionário instável).

## 6. Estrutura BIDS-EEG

Árvore de saída (uma sessão por chamada; arquivos existentes de outros
sujeitos/sessões são preservados):

```
dataset/
├── dataset_description.json
├── participants.tsv
└── sub-<subject>/
    └── ses-<session>/
        └── eeg/
            ├── sub-<subject>_ses-<session>_task-<task>_eeg.edf
            ├── sub-<subject>_ses-<session>_task-<task>_eeg.json
            ├── sub-<subject>_ses-<session>_task-<task>_channels.tsv
            ├── sub-<subject>_ses-<session>_task-<task>_events.tsv
            ├── sub-<subject>_ses-<session>_task-<task>_events.json
            ├── sub-<subject>_ses-<session>_task-<task>_electrodes.tsv
            └── sub-<subject>_ses-<session>_task-<task>_coordsystem.json
```

### 6.1 Entidades e arquivos raiz

- `subject`, `session` e `task` seguem a normalização existente
  (`_normalize_subject`, `_normalize_session`, `_normalize_task`; task
  alfanumérica em minúsculas). Valores inválidos: `InteropError` com o mesmo
  comportamento atual.
- `dataset_description.json`: `Name`, `BIDSVersion` (`1.9.0`),
  `DatasetType="raw"`, `GeneratedBy` com `Name="NIOS"` e `Version=__version__`,
  `License` preservada (“CC0” por padrão).
- `participants.tsv`: cabeçalho
  `participant_id\tspecies\tsex\tnios_version`. Se o arquivo existir, a linha
  do sujeito é substituída/inserida sem duplicar `participant_id` e sem
  remover linhas de outros sujeitos. Ordenação final por `participant_id`.
- Escrita é atômica por arquivo (temporário + renovação) apenas se a
  implementação mantiver simplicidade; o contrato exige que falha de
  validação não deixe árvore parcial no diretório de saída.

### 6.2 `_channels.tsv`

Colunas, nesta ordem:

`name  type  units  sampling_frequency  reference  description`

- `name`: nome BIDS do canal (seção 5.4).
- `type`: `EEG` para todos os canais de sinal.
- `units`: `uV`.
- `sampling_frequency`: `sampling_rate` com `%g`.
- `reference`: `reference` do perfil de montagem ou `unknown`.
- `description`: `edf_label` correspondente, ou vazio se igual ao nome.
- A linha do canal de anotações EDF+ não entra em `channels.tsv`.

### 6.3 `_events.tsv` e `_events.json`

Colunas, nesta ordem:

`onset  duration  sample  trial_type  confidence  artifact_gate  nios_record  nios_channel  value`

- `nios_record="frame"`: uma linha por frame, na ordem dos frames,
  `trial_type=frame.intent`, `confidence`, `artifact_gate`, `sample=i`,
  `onset=frame.timestamp - started_at` com 6 casas decimais,
  `duration=1/sampling_rate`, `nios_channel` e `value` vazios. Essas linhas
  reconstroem `RecorderFrame` no round-trip.
- `nios_record="annotation"`: uma linha por anotação EDF+ da seção 5.5, com
  `trial_type` igual ao código (`nios_gap`, `nios_degradation_transition`,
  etc.), `onset`/`duration` exatos (6 casas decimais, arredondamento
  determinístico), `sample=round(onset * sampling_rate)`,
  `confidence=0`, `artifact_gate=0`, `nios_channel` preenchido quando o
  evento tiver canal e `value` com o payload textual `k=v;k=v`.
- As linhas de anotação nunca viram frames na leitura; apenas linhas
  `nios_record="frame"` (ou, em arquivos legados sem essa coluna, todas as
  linhas) reconstroem frames.
- `_events.json`: descrição de `trial_type` (intenções + códigos `nios_*`),
  `confidence`, `artifact_gate`, `nios_record`, `value`.

### 6.4 `_electrodes.tsv` e `_coordsystem.json`

- `_electrodes.tsv`: `name  x  y  z  type` (metros). Posições vêm de uma
  tabela canônica 10-20/10-10 embutida no código (sem rede), na ordem dos
  canais. Para canal sem posição canônica: `x/y/z = n/a`, `type=EEG`, e o
  sidecar registra `"channel_positions_missing": ["<nome>", ...]`. Nenhuma
  coordenada é inventada.
- `_coordsystem.json`: `EEGCoordinateSystem="MNI"` (ou `"CapTrak"` quando a
  tabela embutida usar esse espaço; a escolha é única e documentada no
  contrato de implementação), `EEGCoordinateUnits="m"`,
  `NiosMontageSource="canonical_table"`,
  `hardware_validated=false`, `disclaimer` do perfil.

## 7. Sidecar `_eeg.json` e manifesto de custódia

### 7.1 Campos BIDS existentes (preservados)

`TaskName`, `SamplingFrequency`, `PowerLineFrequency`, `EEGChannelCount` (= só
canais de sinal, sem anotações), `EEGReference`, `RecordingType`, `Manufacturer`,
`ManufacturersModelName`, `SoftwareVersions` (`NIOS <versão>`),
`NiosSessionId`, `NiosFrameCount`, `NiosArtifactGateFrames`.

`RecordingType` é `"continuous"` no EDF+C e `"discontinuous"` no EDF+D.
`EEGReference` usa `reference` do perfil ou `"unknown"`.
`PowerLineFrequency` usa metadata `power_line_frequency` se presente; senão
`60.0`.

### 7.2 Campos NIOS obrigatórios

```json
{
  "NiosFormat": "edf+|npy",
  "NiosEdfMode": "continuous",
  "NiosVersion": "2.16.0",
  "NiosRecordingStartedAt": 0.0,
  "NiosRecordingEndedAt": 1.0,
  "NiosHeadsetProfile": { "...to_dict()..." } ,
  "NiosHardwareValidated": false,
  "NiosDisclaimer": "Perfil de montagem teórica 10-20; não validado em bancada física.",
  "NiosCustody": {
    "nios_version": "2.16.0",
    "model_artifact_hash_sha256": "<64 hex ou null>",
    "ea_profile_hash_sha256": "<64 hex ou null>",
    "audit_log_root_hash": "<64 hex ou null>",
    "audit_log_events": 0,
    "audit_log_event_counts": {},
    "audit_log_chain_valid": true,
    "provenance_complete": false,
    "missing_fields": ["model_artifact_hash_sha256", "ea_profile_hash_sha256", "audit_log_root_hash"]
  },
  "NiosQuantization": {
    "digital_min": -32768,
    "digital_max": 32767,
    "channels": [
      {"name": "C3", "physical_min": -10.0, "physical_max": 10.0, "gain_uv_per_count": 0.000305, "max_error_uv": 0.0001525, "non_finite_count": 0, "saturated_min_count": 0, "saturated_max_count": 0}
    ]
  },
  "NiosChannelLabels": {"C3": "C3"},
  "NiosWarnings": []
}
```

Regras:

- `NiosCustody` sempre presente no formato acima. Os três hashes são
  validados: quando não nulos, devem ser 64 caracteres hexadecimais
  minúsculos; hash malformado gera `InteropError("invalid_custody_hash")`.
- `model_artifact_hash_sha256` e `ea_profile_hash_sha256` vêm de
  `recording.metadata`. Ausente → `null` e entra em `missing_fields`.
- `audit_log_root_hash` e o resumo vêm de:
  1. objeto `TamperEvidentAuditLog` passado em `audit_log=...` (o mais forte);
  2. `recording.metadata["audit_log_summary"]` já gravado com os mesmos
     campos; ou
  3. `null` com `missing_fields` e `audit_log_chain_valid=null`.
- Quando a fonte é um `TamperEvidentAuditLog`, o exportador chama
  `verify_integrity(log)` (que usa `verify_chain()`). Cadeia inválida gera
  `CryptographicCustodyError` (subclasse de `InteropError`, código
  `audit_chain_invalid`) e nada é gravado; hash malformado gera
  `CryptographicCustodyError` (código `invalid_custody_hash`).
- `audit_log_root_hash` = `log.last_hash` (SHA-256 do último registro; genesis
  `"0"*64` se vazio). `audit_log_events = len(log)`;
  `audit_log_event_counts` = contagem por `event_type`, ordenada; o resumo
  nunca inclui os payloads completos dos registros.
- `provenance_complete` é `true` somente quando os três hashes são não nulos
  e a cadeia é válida (ou não há log declarado? não: exige os três campos
  presentes e `audit_log_chain_valid is true`; log vazio válido conta como
  cadeia válida).
- `NiosHardwareValidated` é sempre boolean e `NiosDisclaimer` é texto não
  vazio; se o perfil não for conhecido, usa `hardware_validated=false` e
  `DEFAULT_MONTAGE_DISCLAIMER`.
- O `NiosHeadsetProfile` é o `to_dict()` completo do perfil, incluindo
  `hardware_validated` e `disclaimer`.

## 8. Leitura e round-trip

- `load_bids_session(...)` ganha suporte nativo a `_eeg.edf` (leitor EDF+
  puro Python, sem MNE obrigatório):
  - Lê cabeçalho, sinais e o canal `EDF Annotations`.
  - Reconstrói canais na ordem dos sinais (exclui o canal de anotações).
  - Reconstrói frames a partir de `_events.tsv` (`nios_record="frame"` ou,
    legado sem a coluna, uma linha por frame). Se o número de frames não
    casar com as amostras do EDF+ (descontando padding), retorna
    `InteropError("frame_count_mismatch")`.
  - Converte cada amostra `d` para µV com
    `x = physical_min + (d - digital_min) * gain_uv_per_count` (ou pela
    fórmula do cabeçalho EDF+).
  - Preserva `intent`, `confidence`, `artifact_gate` e `frame.timestamp =
    started_at_original?` A leitura devolve `timestamp` relativo ao início da
    sessão (`onset` de `_events.tsv`), com `started_at=0.0` (comportamento
    atual do loader); o instante absoluto original fica em
    `metadata["nios_started_at"]`.
  - Reanexa ao `metadata` da sessão: `nios_custody` (cópia de `NiosCustody`),
    `edf_annotations` (lista ordenada de
    `{onset, duration, code, payload}`), `stream_events` e
    `degradation_events` reconstruídos a partir das anotações `nios_*`
    (com `onset_s`), `channels`, `headset_profile`, `edf_format`.
  - `audit_log_root_hash` e os hashes de custódia são preservados em
    `metadata["nios_custody"]`; a leitura não tenta “revalidar” a cadeia,
    apenas confere o formato dos hashes.
- Compatibilidade: `.npy`/`.npz` continuam suportados pelo loader (v2.8) e
  pelo escritor com `format="npy"` explícito. O padrão passa a ser
  `format="edf"`; `format` aceita `"edf"` e `"npy"` (outros valores:
  `InteropError("unsupported_export_format")`).
- `export_bids_session` retorna `BidsExport` estendido com `format`,
  `edf_mode`, `annotations_count`, `electrodes_file`, `coordsystem_file` e
  `custody` (resumo dict), mantendo os campos atuais e `to_dict()`.

## 9. API, CLI e erros

### 9.1 API Python

- `export_bids_session(recording_or_path, output_dir, *, subject_id="01",
  session_id="01", task="rest", password=None, format="edf",
  edf_mode="continuous", recorded_at=None, non_finite="reject",
  physical_range="auto", physical_bounds=None, audit_log=None)`.
- `load_bids_session(...)` e `import_external_bids(...)` mantêm assinaturas
  atuais (sem quebra).
- `validate_bids_export(bids_dir, *, subject_id, session_id, task)` retorna
  lista de erros (vazia = válido), no mesmo padrão de
  `validate_paired_reports`/`validate_chaos_report`: valida árvore, JSON,
  TSV, EDF+ (cabeçalho, tamanho, anotações) e custódia.
- Novo módulo `src/nios/edf_plus.py` (escritor/leitor EDF+ puro) ou funções
  em `interop.py`; a escolha de organização fica para a implementação, desde
  que os nomes públicos acima fiquem em `nios.interop` (e exportados em
  `nios` quando fizer sentido). Sem dependência externa nova.

### 9.2 CLI

- `nios export-bids <file> <output> --subject ... --session ... --task ...
  [--password ...] [--format edf|npy] [--edf-mode continuous|discontinuous]
  [--non-finite reject|annotate] [--physical-range auto|fixed]
  [--recorded-at ISO8601] [--json]`.
- `nios import-bids <dir> --subject ... [--session ...] [--task ...]`
  continua funcionando e lê `.edf` sem MNE.
- Códigos de saída: 0 em sucesso; diferente de 0 em `InteropError`, com
  mensagem determinística em stderr e `--json` com `{"ok": false, "error":
  "<código>", "message": "..."}`.

### 9.3 Códigos de erro estáveis (`InteropError`)

`empty_recording`, `inconsistent_channels`, `invalid_sampling_rate`,
`non_uniform_timestamps`, `non_monotonic_timestamps`,
`event_timestamp_out_of_range`, `channel_count_mismatch`,
`non_finite_sample`, `edf_header_precision`, `invalid_channel_label`,
`channel_name_too_long`, `invalid_channel_name`, `channel_label_collision`,
`invalid_annotation_text`, `missing_edf_segments`,
`invalid_custody_hash`, `audit_chain_invalid`,
`unsupported_export_format`, `frame_count_mismatch`,
`invalid_bids_export`.

`InteropError` continua subclasse de `ValueError`; o texto inclui o código
entre colchetes (`[non_finite_sample] ...`) para CLI e testes.

## 10. Testes previstos (TDD — escrever antes da implementação)

Arquivo `tests/test_bids_edf_export.py` (novo), com casos pequenos e
determinísticos (sem rede, sem MNE obrigatório):

1. **Round-trip EDF+:** `SessionRecording` sintética (3 canais, 250 Hz, 20
   frames) → `export_bids_session(format="edf")` → `load_bids_session` →
   mesmo número de canais/frames, intents, confiança, artifact gate,
   timestamps (tolerância de amostra) e erro máximo de quantização ≤ `s/2 + 1e-9`
   por canal; hashes de custódia e versão preservados em `metadata`.
2. **Constantes e amplitudes:** canal constante (span mínimo 1 µV) e canal com
   valores grandes/negativos; erro de quantização dentro do limite; precision
   do cabeçalho EDF+ rejeitada com `edf_header_precision` quando o span não
   couber.
3. **NaN/Inf:** `non_finite="reject"` falha com `non_finite_sample` e não cria
   árvore; `non_finite="annotate"` grava anotação `nios_non_finite` com
   onset/duração exatos, contadores no sidecar e nunca trata o valor como
   válido.
4. **Saturação:** `physical_range="fixed"` limita aos trilhos, anota
   `nios_saturation` por intervalo/canal, registra contadores; valores dentro
   do range mantêm erro ≤ `s/2`.
5. **Rótulos:** nome > 16 bytes no EDF+, nome > 61 no BIDS, caractere não
   ASCII, colisão após normalização/corte (erro `channel_label_collision`,
   sem truncar em silêncio), ordem preservada; nomes iguais em
   `channels.tsv`/`electrodes.tsv`.
6. **Lacunas e eventos:** `stream_events` com `gap` (samples_lost > 0),
   `invalid_window`, `watchdog`, `reconnected` e `degradation_events` com
   `degradation_transition` geram anotações EDF+ com onset relativo exato,
   linhas `nios_record="annotation"` em `_events.tsv` e nenhum zero
   introduzido no sinal (comparar amostras antes/depois).
7. **Intenções:** cada frame gera anotação `nios_intent` e linha
   `nios_record="frame"`; leitura reconstrói os frames sem confundir
   anotações com frames.
8. **Timestamp fora da faixa / não uniforme:** eventos fora da sessão,
   timestamps irregulares (> meia amostra) ou não monotônicos falham com os
   códigos da seção 9.3; `payload["onset_s"]` tem precedência.
9. **Árvore BIDS:** `dataset_description.json`, `participants.tsv`
   (merge sem duplicar sujeito, preservando outros), `_eeg.edf`,
   `_eeg.json`, `_channels.tsv`, `_events.tsv`, `_events.json`,
   `_electrodes.tsv`, `_coordsystem.json`; colunas e ordem exatas; canais
   `EEGChannelCount` não incluem anotações.
10. **Eletrodos 10-20:** posições canônicas para C3/Cz/C4/O1 etc.;
    canal fora da tabela vira `n/a` e entra em
    `NiosWarnings`/`channel_positions_missing`, sem coordenada inventada;
    `hardware_validated=false` e disclaimer presentes.
11. **Custódia:** `model_artifact_hash_sha256`, `ea_profile_hash_sha256`,
    `audit_log_root_hash` (de `TamperEvidentAuditLog` real), contagem de
    eventos e resumo por tipo; `provenance_complete=true` com os três hashes
    e cadeia válida; campos ausentes viram `null`/`missing_fields` com
    `provenance_complete=false`; hash malformado e cadeia adulterada
    (`simulate_tampering`) falham sem gravar árvore.
12. **EDF+C × EDF+D:** padrão contínuo grava EDF+C; `edf_mode="discontinuous"`
    sem `edf_segments` falha; com segmentos válidos grava EDF+D e a leitura
    reconstrói os frames dentro dos segmentos.
13. **Determinismo:** duas exportações da mesma sessão + `recorded_at` + audit
    log produzem `.edf`, JSON e TSV byte a byte idênticos.
14. **Legado e leitura externa:** `format="npy"` continua exportando/ledo
    como na v2.8; `load_bids_session` lê EDF+ sem MNE; arquivos `.npy`
    legados sem coluna `nios_record` continuam válidos.
15. **Validador e CLI:** `validate_bids_export` retorna `[]` para exportação
    válida e erros para árvore/JSON/TSV/EDF adulterados; `nios export-bids
    --json` e `nios import-bids` funcionam em `tmp_path`; erro retorna código
    diferente de 0 e JSON `ok: false`.
16. **Regressão:** testes atuais de `tests/test_interop.py`,
    `tests/test_import_external_bids.py` e `tests/test_interop_helpers.py`
    atualizados apenas onde o padrão `.npy → .edf` mudar, mantendo os casos
    de compatibilidade.

## 11. Critérios de aceite

- Contrato aprovado pelo usuário antes da implementação.
- Testes escritos primeiro e confirmados em vermelho (ImportError/falha de
  coleta) antes do código de produção.
- `tests/test_bids_edf_export.py` verde; suíte completa sem skips.
- `scripts/quality_gate.py` com `result: ok` (pytest/cobertura ≥ 93%, ruff,
  mypy, métricas e validadores existentes).
- Nenhuma dependência nova obrigatória; sem rede, sem hardware físico, sem
  alegação de tempo real.
- Documentação atualizada (`CHANGELOG.md`,
  `docs/specs/IMPLEMENTATION_ROADMAP_v2.md`, `docs/specs/V2_17_PLAN.md`),
  versão mantida em `2.16.0`; sem commit/tag/push sem autorização explícita.
- Relatório de audit aberto do usuário (`NIOS v2 — Relatório de Auditoria de
  Código`) não é editado por esta frente.

## 12. Decisões para revisão

1. **EDF+C padrão; EDF+D só com `edf_segments` explícitos.** Aceita?
2. **Formato padrão passa a `.edf`; `.npy` fica como `format="npy"` legado.**
   Aceita a quebra de padrão com atualização dos testes v2.8?
3. **Leitor EDF+ puro em Python** (MNE fica só para `.fif/.vhdr/.set`).
   Aceita?
4. **NaN/Inf: padrão rejeitar; modo `annotate` só explícito.** Aceita?
5. **Rótulos: EDF+ 16 bytes ASCII, BIDS 61 caracteres, colisão é erro (sem
   truncamento automático).** Aceita?
6. **`_coordsystem.json` incluído além da lista original** (exigido pelo BIDS
   quando há `_electrodes.tsv`). Aceita?
7. **Custódia:** campos sempre presentes; ausência vira `null` +
   `provenance_complete=false`; cadeia de auditoria inválida bloqueia a
   exportação. Aceita?
8. **Anotações de eventos em `_events.tsv` com `nios_record="annotation"` e
   frames com `nios_record="frame"`**, mantendo o loader legado. Aceita?
