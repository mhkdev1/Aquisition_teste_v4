# Relatório de treino — modelo esquerda/direita (2 classes)

_Gerado em 05/08/2026 17:57._

## Resumo
- Acurácia de validação **unificada**: **82.4%** (melhor época: 5/20)
- Amostras: 1850 no total — 1480 de treino, 370 de validação
- Modelo salvo: `EEGMNE_out_TCC/models\cnn2d_lr_20260805_175753.pt` (cópia p/ inferência em `EEGMNE_out_TCC/models/cnn2d_lr.pt`)

## Composição dos dados (por origem)
| origem | amostras |
|---|---|
| original (EDF) | 1800 |
| movimento | 20 |
| imagetica | 30 |

## Acurácia por grupo (validação — só a separação esquerda/direita)
| grupo | amostras (val) | acurácia |
|---|---|---|
| original (EDF) | 360 | 82.8% |
| movimento | 4 | 50.0% |
| imagetica | 6 | 83.3% |
| **unificado** | 370 | **82.4%** |

## Estado de descanso (por incerteza)
Regra: se |p_esquerda − p_direita| < REST_MARGIN (0.2), a amostra vira **descanso** (o modelo está em dúvida). Na validação, **29/370** amostras (8%) caíram nesse limiar.

## Overfitting / underfitting
Sem sinais fortes de over/underfitting: treino e validação caminham juntos ao longo das épocas.

## Arquivos gerados
- Curvas de treino: `reports\20260805_175753\curvas_treino.png`
- Inferências da validação (CSV): `reports\20260805_175753\inferencias_val.csv`