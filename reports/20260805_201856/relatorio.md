# Relatório de treino — modelo esquerda/direita (2 classes)

_Gerado em 05/08/2026 20:18._

## Resumo
- Acurácia de validação **unificada**: **80.5%** (melhor época: 21/30)
- Amostras: 1850 no total — 1480 de treino, 370 de validação
- Modelo salvo: `EEGMNE_out_TCC/models\cnn2d_lr_scratch_20260805_201856.pt` (cópia p/ inferência em `EEGMNE_out_TCC/models/cnn2d_lr_scratch.pt`)

## Composição dos dados (por origem)
| origem | amostras |
|---|---|
| original (EDF) | 1800 |
| movimento | 20 |
| imagetica | 30 |

## Acurácia por grupo (validação — só a separação esquerda/direita)
| grupo | amostras (val) | acurácia |
|---|---|---|
| original (EDF) | 360 | 81.1% |
| movimento | 4 | 25.0% |
| imagetica | 6 | 83.3% |
| **unificado** | 370 | **80.5%** |

## Overfitting / underfitting
Sem sinais fortes de over/underfitting: treino e validação caminham juntos ao longo das épocas.

## Arquivos gerados
- Curvas de treino: `reports\20260805_201856\curvas_treino.png`
- Inferências da validação (CSV): `reports\20260805_201856\inferencias_val.csv`