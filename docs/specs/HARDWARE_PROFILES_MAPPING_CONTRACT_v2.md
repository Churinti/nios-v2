# NIOS v2.16 — Contrato de Perfis de Hardware e Mapeamento Topográfico (Frente 8)

| Campo | Valor |
|-------|-------|
| **Status** | Aprovado e implementado (testes primeiro; gate completo verde) |
| **Data** | 2026-12-22 |
| **Versão alvo** | v2.16.0 |
| **Versão atual** | 2.15.0 (sem bump até a etapa de release) |
| **Relacionados** | `V2_16_PLAN.md` (Frente 8), `HARDWARE_INTEGRATION_CONTRACT_v2.md`, `STREAM_DEGRADATION_EXPLAINABILITY_CONTRACT_v2.md` |

## 1. Objetivo e princípios

Fechar a última frente técnica da v2.16.0:

1. Adicionar dois perfis de montagem: **OpenBCI Ganglion 4ch** e
   **g.tec Unicorn Hybrid Black 8ch**.
2. Avaliar compatibilidade topográfica com os **7 canais motores canônicos**
   do NIOS e rotear os canais motores disponíveis, com aviso explícito ou
   recusa fail-closed quando não houver canal motor.
3. Fixar transparência obrigatória em todo perfil: metadado
   `hardware_validated = False` e texto de montagem teórica não validada em
   hardware físico.

Princípios:

- **Perfil de montagem; não validado em hardware físico.** Nenhuma mensagem,
  doc ou UI pode afirmar validação em bancada ou em dispositivo real.
- **Sem hardware físico**, sem driver novo, sem alegação de "tempo real".
- **Contrato antes do código**; testes determinísticos primeiro.
- **Compatibilidade preservada:** os 6 perfis existentes continuam no catálogo
  com os mesmos ids, canais, taxas e comportamento padrão do
  `SignalHarmonizer`.
- **Fail-closed só onde declarado:** apenas no modo `motor_mode=True` sem
  nenhum canal motor canônico disponível.

## 2. Perfis de montagem

Módulo: `src/nios/hardware_profiles.py`.

### 2.1 Novos perfis (ids estáveis)

| Campo | `ganglion_4ch` | `unicorn_8ch` |
|-------|----------------|---------------|
| `name` | OpenBCI Ganglion 4-channel | g.tec Unicorn Hybrid Black 8-channel |
| `manufacturer` | OpenBCI | g.tec medical engineering |
| `channels` | `("Fp1", "Fp2", "O1", "O2")` | `("Fz", "C3", "Cz", "C4", "Pz", "Oz", "PO7", "PO8")` |
| `sampling_rate` | `200.0` | `250.0` |
| `reference` | `"linked_ears"` | `"linked_ears"` |
| `hardware_validated` | `False` | `False` |
| `disclaimer` | texto fixo da seção 2.3 | texto fixo da seção 2.3 |

Observações declaradas em `notes`:

- `ganglion_4ch`: montagem 10-20 frontal/occipital; **sem canais motores
  canônicos**, portanto não serve para imagética motora no NIOS sem remontagem.
- `unicorn_8ch`: montagem 10-20 mista; inclui `C3`, `Cz` e `C4`
  (cobertura motora parcial).

O catálogo passa de 6 para **8 perfis**, na ordem: os 6 existentes +
`ganglion_4ch` + `unicorn_8ch`.

### 2.2 Metadados obrigatórios em `HeadsetProfile`

Novos campos no dataclass `HeadsetProfile`:

```python
hardware_validated: bool = False
disclaimer: str = DEFAULT_MONTAGE_DISCLAIMER
```

Texto fixo (`DEFAULT_MONTAGE_DISCLAIMER`):

> "Perfil de montagem teórica 10-20; não validado em bancada física."

Regras:

- `HeadsetProfile.__post_init__` valida `isinstance(hardware_validated, bool)`
  e `disclaimer.strip()` não vazio; inválido levanta `HardwareProfileError`.
- Todo perfil do catálogo tem `hardware_validated = False` e o disclaimer
  padrão.
- `HeadsetProfile.to_dict()` passa a incluir `hardware_validated` e
  `disclaimer` (além dos campos atuais).
- `nios devices --json` e a tabela da UI herdam os campos via `to_dict()`;
  a UI mostra o rótulo **"perfil de montagem; não validado em hardware
  físico"** junto ao catálogo (sem remover colunas atuais).

### 2.3 Canais motores canônicos

Fonte única: `RIEMANN_CHANNELS` de `nios.data.motor_imagery`
(`("C3", "C4", "Cz", "FC3", "FC4", "CP3", "CP4")`).

Em `hardware_profiles.py`:

- `MOTOR_CANONICAL_CHANNELS: tuple[str, ...] = RIEMANN_CHANNELS` (alias
  ordenado; sem redefinir a lista).
- Correspondência por nome **sem diferenciar maiúsculas/minúsculas**; os
  nomes canônicos de saída são os de `MOTOR_CANONICAL_CHANNELS`.

### 2.4 Avaliação de cobertura motora

Dataclass congelado `MotorCoverage`:

| Campo | Tipo | Regra |
|-------|------|-------|
| `available` | `tuple[str, ...]` | canais motores canônicos presentes, na ordem canônica |
| `missing` | `tuple[str, ...]` | canais canônicos ausentes, na ordem canônica |
| `coverage_ratio` | `float` | `len(available) / len(MOTOR_CANONICAL_CHANNELS)` |
| `status` | `str` | `"full"` (7/7), `"partial"` (1–6/7), `"none"` (0/7) |
| `compatible` | `bool` | `True` quando `status in ("full", "partial")` |
| `reason` | `str | None` | `None` se compatível; `"incompatible_motor_montage"` se `status == "none"` |

Função: `assess_motor_coverage(profile_or_channels)` aceita
`HeadsetProfile`, `str` (id do perfil) ou sequência de nomes de canais e
devolve `MotorCoverage`. Entrada vazia levanta `HardwareProfileError`.

Tabela esperada para o catálogo:

| Perfil | Canais motores disponíveis | Status |
|--------|----------------------------|--------|
| `openbci_cyton_8` | `C3`, `C4` | partial |
| `openbci_daisy_16` | `C3`, `Cz`, `C4` | partial |
| `muse_4ch` | nenhum | none |
| `emotiv_epoc_14` | nenhum | none |
| `neurosity_crown_8` | `C3`, `C4`, `CP3`, `CP4` | partial |
| `standard_10_20_22ch` | `C3`, `Cz`, `C4`, `FC3`, `FC4` | partial |
| `ganglion_4ch` | nenhum | none |
| `unicorn_8ch` | `C3`, `Cz`, `C4` | partial |

Nenhum perfil atual tem cobertura 7/7; `"full"` permanece suportado para
perfis customizados.

## 3. `SignalHarmonizer` — aviso e modo motor

### 3.1 Comportamento padrão (`motor_mode=False`, novo default)

- Nenhuma mudança nos dados, canais, taxa ou qualidade já calculados.
- `HarmonizedSignal.metadata` ganha, sempre:
  - `motor_status`: `"full" | "partial" | "none"`;
  - `motor_channels_available`: lista de canais canônicos presentes nos
    canais harmonizados (`channels`);
  - `motor_channels_missing`: lista canônica ausente;
  - `motor_coverage_ratio`: float;
  - `topographic_warning`: string ou `None`.
- `topographic_warning`:
  - `None` quando `motor_status == "full"`;
  - texto fixo de aviso quando `partial` (cobertura parcial: lista de canais
    disponíveis e ausentes);
  - texto fixo de aviso quando `none` (sem canais motores canônicos; não usar
    para imagética motora).
- O aviso é **descritivo** e não altera a decisão do decodificador.

### 3.2 Modo motor (`motor_mode=True`)

Novo argumento de construtor: `motor_mode: bool = False`.

- `target_channels` padrão (quando `None`): os canais canônicos disponíveis no
  perfil, na ordem canônica (`available` de `MotorCoverage`).
- Se a cobertura nos canais alvo efetivos for `"none"`
  (ex.: `ganglion_4ch`, `muse_4ch`, `emotiv_epoc_14`, ou `target_channels`
  explícito sem canal motor): levanta `HardwareProfileError` com mensagem
  iniciada por `incompatible_motor_montage:` e os canais faltantes. A
  validação ocorre no construtor e é reconferida em `harmonize()`.
- Cobertura `"partial"`: roteia apenas os canais motores disponíveis e grava
  em `HarmonizedSignal.metadata`:
  - `motor_mode = True`;
  - `motor_channels_selected`: canais efetivamente roteados (ordem canônica);
  - `topographic_warning`: texto fixo de cobertura parcial.
- Cobertura `"full"`: roteia os 7 canais, `topographic_warning = None`.
- `motor_mode=True` com `target_channels` explícito: os canais alvo são a
  interseção entre `target_channels` e os canais motores canônicos presentes
  no perfil, na ordem canônica; interseção vazia → `incompatible_motor_montage`.
- Sem `motor_mode`: `muse_4ch`, `ganglion_4ch`, `emotiv_epoc_14` e demais
  perfis continuam harmonizando normalmente (sem exceção), apenas com
  `topographic_warning` no metadata.

Textos fixos:

- Parcial:
  > "Cobertura motora parcial: o perfil de montagem não cobre todos os canais motores canônicos; use apenas os canais disponíveis."
- Nenhuma:
  > "Sem canais motores canônicos neste perfil de montagem; não usar para imagética motora."
- Incompatibilidade:
  > `incompatible_motor_montage: perfil sem canais motores canônicos (missing: ...)`

## 4. Integração, compatibilidade e UI

- Nenhum driver, dependência ou protocolo novo.
- Drivers LSL/hardware existentes não são alterados; o contrato é de
  metadados e harmonização.
- Compatibilidade exigida: os 6 perfis atuais mantêm ids, canais, taxas,
  `to_dict()` (com os dois campos novos), testes atuais de notch,
  reamostragem, qualidade e harmonização. Ajustes permitidos apenas nos testes
  que fixam a contagem/lista exata do catálogo.
- `dashboard`/`nios.labs.research_lab.render_reach_tab`: tabela de perfis
  mostra `hardware_validated` e o disclaimer (ou o rótulo
  "perfil de montagem; não validado em hardware físico"); o aviso
  topográfico do `HarmonizedSignal` é exibido quando presente. Nenhuma
  dependência nova.
- `nios devices` (texto e `--json`) mostra os 8 perfis e inclui os metadados
  via `to_dict()`.

## 5. Testes determinísticos previstos (TDD)

Arquivo previsto: `tests/test_hardware_profiles_v216.py` (mais ajuste da
contagem do catálogo em `tests/test_hardware_profiles.py`).

Casos obrigatórios:

1. **Catálogo:** 8 perfis; `ganglion_4ch` com 4 canais e 200 Hz;
   `unicorn_8ch` com 8 canais e 250 Hz; todos com `hardware_validated=False`
   e disclaimer padrão em `to_dict()`.
2. **Validação de metadados:** `hardware_validated` não booleano ou disclaimer
   vazio levantam `HardwareProfileError`.
3. **Cobertura motora:** tabela da seção 2.4 conferida para todos os perfis;
   correspondência sem diferenciar maiúsculas/minúsculas; entrada vazia
   levanta `HardwareProfileError`; perfil customizado com os 7 canais dá
   `status="full"`.
4. **Roteamento `motor_mode`:** `unicorn_8ch` em `motor_mode` seleciona
   `("C3", "Cz", "C4")` e emite aviso parcial; perfil customizado com 7
   canais seleciona os 7 e não emite aviso; `ganglion_4ch`, `muse_4ch` e
   `emotiv_epoc_14` em `motor_mode` levantam
   `HardwareProfileError("incompatible_motor_montage: ...")`.
5. **`target_channels` em `motor_mode`:** explícito com canal motor parcial
   faz interseção; explícito sem canal motor levanta
   `incompatible_motor_montage`.
6. **Aviso fora do modo motor:** `ganglion_4ch` em modo padrão harmoniza
   normalmente (dados/taxa/qualidade intactos) e traz
   `topographic_warning` de "sem canais motores"; `unicorn_8ch` traz aviso
   parcial; perfil customizado 7/7 traz `topographic_warning is None`.
7. **Compatibilidade:** os 6 perfis existentes continuam no catálogo e
   harmonizam com os mesmos canais/taxas; nenhuma exceção nova fora de
   `motor_mode`.
8. **CLI e UI:** `nios devices --json` inclui os 8 perfis com
   `hardware_validated` e `disclaimer`; a aba de alcance mostra o rótulo de
   montagem não validada e o aviso topográfico. Testes de UI com stub de
   `streamlit`, sem navegador e sem dependência nova.

## 6. Critérios de aceite

- [x] Contrato aprovado.
- [x] Testes escritos primeiro e falhando antes da implementação.
- [x] Perfis `ganglion_4ch` e `unicorn_8ch` no catálogo com metadados
      obrigatórios (`hardware_validated=False`, disclaimer fixo).
- [x] `assess_motor_coverage` e `motor_mode` do `SignalHarmonizer`
      implementados; `incompatible_motor_montage` fail-closed quando não há
      canal motor.
- [x] Aviso topográfico explícito em cobertura parcial/ausente, sem alterar
      decodificação nem dados fora do modo motor.
- [x] Compatibilidade dos 6 perfis existentes preservada.
- [x] UI e CLI mostram "perfil de montagem; não validado em hardware físico".
- [x] `V2_16_PLAN.md` e `CHANGELOG.md` atualizados; versão continua `2.15.0`.
- [x] Gate completo verde: `result: ok`.
- [x] Nenhum commit/tag/push sem autorização explícita.

## 7. Fora de escopo

- Validação em hardware físico ou bancada.
- Drivers novos para Ganglion/Unicorn ou aquisição Bluetooth/serial.
- Interpolação espacial de canais ausentes (sem inventar sinal motor).
- Re-treino dos artefatos ONNX ou mudança dos 7 canais canônicos.
- Alegação de "tempo real".
- Dependências pesadas de visualização.
