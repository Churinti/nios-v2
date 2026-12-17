# NIOS v2.0 — BCI Drivers Contract

## Visão Geral

A Camada de Drivers BCI abstrai o hardware de interface cérebro–computador. Suporta OpenBCI (Cyton, Ganglion, Daisy), Neuralink (placeholder para hardware real) e driver simulado para desenvolvimento.

## Interface BaseBCIDriver

Todos os drivers devem implementar esta interface:

| Método | Assinatura | Descrição |
|--------|-----------|-----------|
| connect() | -> bool | Conecta ao hardware BCI |
| disconnect() | -> bool | Desconecta do hardware |
| read_signal() | -> NeuralSignal | Lê sinal neural bruto |
| calibrate() | -> CalibrationResult | Executa calibração do hardware |
| get_channel_count() | -> int | Retorna número de canais |
| get_sample_rate() | -> int | Retorna taxa de amostragem |

## Driver OpenBCI

### Protocolo

- Byte de início: 0xA0
- Tamanho do pacote: 33 bytes
- Estrutura: [0xA0][sample_index(1)][8 canais EEG × 3 bytes][3 canais AUX × 3 bytes][checksum(1)]

### Conversão

- Dados brutos de 24 bits com complemento de dois
- Fator de escala: 0.002235 µV por bit (ganho padrão 24×)
- Canais: 8 EEG + 3 AUX = 11 canais totais

### Portas Suportadas

- /dev/ttyUSB0 (Linux)
- /dev/ttyACM0 (Linux)
- COM1–COM10 (Windows)

## Driver Neuralink

### Status

Placeholder para hardware real. Implementa a interface BaseBCIDancer mas retorna sinal simulado até que o hardware Neuralink esteja disponível.

### Métodos

- connect(): retorna True (simulado)
- read_signal(): retorna NeuralSignal com dados sintéticos
- calibrate(): retorna CalibrationResult com qualidade 0.95

## Driver Simulado

### Uso

Para desenvolvimento e testes sem hardware físico.

### Características

- Sinal sintético com ruído gaussiano
- Canais configuráveis (padrão: 8)
- Taxa de amostragem configurável (padrão: 250 Hz)
- Qualidade de sinal simulada (0.8–0.95)

## Critérios de Aceitação

- [ ] Interface BaseBCIDriver definida
- [ ] Driver OpenBCI interpreta pacotes de 33 bytes com 8 canais EEG
- [ ] Driver Neuralink implementa interface (placeholder)
- [ ] Driver simulado para desenvolvimento
- [ ] Todos os drivers retornam NeuralSignal padronizado
