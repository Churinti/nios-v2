# NIOS v2.15 — Contrato de Calibração e Confiança (Fase 4)

| Campo | Valor |
|-------|-------|
| **Status** | Implementado — backend, captura trial a trial, painel de confiança e auditoria de perfis |
| **Data** | 2026-12-20 |
| **Versão alvo** | v2.15.0 |
| **Relacionados** | `RESILIENT_STREAM_CONTRACT_v2.md`, `SCIENTIFIC_BENCHMARK_CONTRACT_v2.md`, `SECURITY_FIREWALL_CONTRACT_v2.md`, `IMPLEMENTATION_ROADMAP_v2.md` (frentes 1, 3 e 5) |

## 1. Objetivo

Fechar a lacuna entre confiança do modelo e acerto real, com proveniência
científica e sem vazamento de teste. Toda métrica declara **dataset**, **coorte**
e **N**. Amostra pequena mostra incerteza, não uma precisão solta.

## 2. Regras científicas

- O calibrador de temperatura é ajustado **apenas** em split `calibration` ou
  `validation`. `fit_calibrator(..., split="test")` é rejeitado.
- A avaliação recebe um calibrador já ajustado e **nunca** refaz o fit.
- Saídas sempre carregam `dataset`, `cohort`, `n` e o bloco `calibrator`
  (`fit_split`, `fit_n`, `temperature`, `threshold`).
- `small_sample=True` quando `n < min_samples` (padrão 30), com aviso explícito.
- Incerteza: intervalo de Wilson 95% para acurácia (global e por sujeito) e
  bootstrap 95% para ECE e Brier.
- Por sujeito (`subject_ids`) replica dataset, coorte, N e intervalo de Wilson.

## 3. Métricas e curvas

- ECE e Brier antes e depois da temperatura; curva de confiabilidade.
- `risk_coverage_curve`: para cada limiar de aceitação, cobertura, risco
  (erro entre aceitos), contagem e intervalo de Wilson do risco.
- `GuidedCalibrationProtocol.history()` guarda cada tentativa (aceita ou
  rejeitada) com rótulo, forma e índice coletado, para captura trial a trial.

## 4. Auditoria de perfis

- `save_subject_profile` e `load_subject_profile` aceitam `audit_log` e
  `actor`; gravam `subject_profile` com `action`, `success`, `encrypted`,
  nome do arquivo, chaves de metadata (save) e detalhe truncado (load).
- `NeuralAPI.save_ea_reference` e `load_ea_reference` aceitam `audit_log` e
  `actor`; gravam `ea_profile` com `action`, `success`, `encrypted` e nome do
  arquivo.
- Senha e payload nunca entram no audit log; falhas também são registradas.

## 5. Implementado (2026-12-20)

- `nios.confidence`: `wilson_interval`, `risk_coverage_curve`,
  `TemperatureCalibrator`, `fit_calibrator`, `evaluate_calibrator`.
- `nios.calibration`: histórico trial a trial e auditoria dos perfis de sujeito.
- `nios.neural_api`: auditoria dos perfis EA (salvar e carregar).
- Exportados em `nios`.
- Testes: `tests/test_calibration_confidence.py` (10 casos).

## 6. Dashboard (2026-12-20)

- Captura trial a trial na aba Neural: cue atual, progresso, aceitar/rejeitar,
  tabela do histórico (`history()`) e calibração ao completar o protocolo.
- Painel "Calibração e confiança": carrega um relatório JSON
  (`nios-calibration-report`, gerado por `evaluate_calibrator`) e mostra
  dataset, coorte, N, temperatura, ECE/Brier antes e depois, acurácia com
  intervalo de Wilson, aviso de amostra pequena e tabela cobertura x risco.
- Perfil EA e perfil de sujeito no dashboard usam `audit_log` do sistema
  (`TamperEvidentAuditLog`), com `actor="dashboard"`.
- Testes: `tests/test_calibration_dashboard.py` (5 casos).

## 7. Fora desta entrega

- Explicabilidade de abstenção/bloqueio e contribuição canal/banda como
  diagnóstico.
- Sem hardware físico; nenhuma alegação de calibração em bancada real.
