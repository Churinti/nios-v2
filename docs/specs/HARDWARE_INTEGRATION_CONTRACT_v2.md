# NIOS v2.0 — Hardware Integration Contract (Neuralink & OpenBCI)

## Visão Geral

Suporte a hardware BCI real: OpenBCI (Cyton, Ganglion, Daisy) e Neuralink (placeholder para hardware futuro).

## OpenBCI

### Placas Suportadas

| Placa | Canais EEG | Canais AUX | Taxa Máxima |
|-------|-----------|-----------|-------------|
| Cyton | 8 | 3 | 250 Hz |
| Ganglion | 4 | 1 | 200 Hz |
| Daisy | 16 | 3 | 125 Hz |

### Protocolo de Comunicação

- Porta serial (USB)
- Baud rate: 115200
- Pacote: 33 bytes, início 0xA0
- Checksum: XOR de todos os bytes exceto o último

### Conversão de Dados

- 24 bits com complemento de dois
- Escala: 0.002235 µV/bit (ganho 24×)
- Filtro de notch 60 Hz opcional

## Neuralink

### Status

Placeholder. Interface implementada mas retorna dados simulados até hardware real estar disponível.

### Preparação

- Interface BaseBCIDriver implementada
- Estrutura de dados NeuralSignal pronta
- Callbacks de evento definidos

## Critérios de Aceitação

- [ ] Driver OpenBCI interpreta 8 canais EEG de pacotes 33 bytes
- [ ] Driver Neuralink implementa interface BaseBCIDriver
- [ ] Conexão/desconexão serial funcional
- [ ] Leitura de sinal em tempo real
- [ ] Calibração de hardware
