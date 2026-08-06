# CLAUDE.md

Contexto do projeto para agentes de IA. Leia isto **antes** de abrir os códigos —
cobre o essencial sem precisar reler tudo. Detalhe função-a-função: [PIPELINE.txt](PIPELINE.txt).

## O que é

BCI de **Motor Imagery** (mão direita / mão esquerda / descanso). Captura EEG ao vivo
de um capacete **OpenBCI Cyton** (via BrainFlow) e classifica com uma **CNN2D** treinada
no TCC sobre o dataset **EEGBCI/PhysioNet** (eegmmidb). O mesmo modelo também pode ser
re-treinado (fine-tuning) juntando o PhysioNet com as gravações do próprio usuário, e
opcionalmente aciona um servo (ESP32) por serial.

## A regra de ouro (não quebre)

O pré-processamento do TCC é o **MANDANTE** e é **idêntico** para EDF (PhysioNet) e CSV
(OpenBCI). Qualquer mudança nele tem que valer para os dois lados:

```
notch 60 Hz → bandpass 0.5–35 Hz (FIR firwin) → referência média (CAR)
→ resample 128 Hz → janela 5 s (641 amostras) → detrend linear → z-score por canal
```

Vive em `_filter_chain()` (bci.py), chamado por `load_epochs_edf()` (EDF) e
`load_window_csv()` (CSV @250 Hz, que ainda faz reflect-pad + downsample 250→128).

## Comandos

```bash
python bci.py capture     # grava OpenBCI → recordings/*.csv   (ou: python capturar.py)
python bci.py classify    # infere os CSV de recordings/       (ou: python inferir.py)
python bci.py classify --edf   # infere os EDF do PhysioNet
python bci.py train       # fine-tuning do checkpoint + seus CSV (ou: python retreinar.py)
python bci.py images      # (re)gera imagens-dica do experimento
python plot_channels.py [csv]  # plota os canais de um CSV
python test_servo.py      # self-check da lógica pura do servo
```

As 3 etapas são **independentes**: dá para capturar sem treinar. Tudo é configurado em
`config.py` (nenhum parâmetro solto nos scripts).

## Mapa de arquivos

| Arquivo | Papel |
|---|---|
| `bci.py` | Principal. 4 subcomandos + modelo `StandardCNN2D` + toda a cadeia de pré-proc, treino e classificação. |
| `config.py` | **Todos** os parâmetros (10 seções: hardware, canais, tempos, classes, filtros, UI, saída, IA, treino, servo). |
| `servo.py` | Inferência de 1 época + aciona servo (ESP32) por serial. Menu interativo. Reusa tudo do bci.py. |
| `capturar.py` / `inferir.py` / `retreinar.py` | Wrappers finos que só chamam os `cmd_*` do bci.py (pedidos pelo usuário). |
| `plot_channels.py` | Plota canais de um CSV gravado. |
| `test_servo.py` | Testes (`token_for`, parse de nome de EDF). |
| `PIPELINE.txt` | Documentação completa: cada arquivo, cada função, fluxos passo a passo. |

## Dados e modelos

- `EEGMNE/` — EDFs do PhysioNet (eegmmidb). Nomes `SxxxRyy.edf`. Runs de mão: 3,4,7,8,11,12
  (3,7,11 = movimento real; 4,8,12 = imagética — o treino usa **os dois juntos**).
- `recordings/Sxxx_Ry/` — CSVs capturados. Nome `SxxxRy_<CODE>_<nnn>.csv` + `_labels.csv`.
- `EEGMNE_out_TCC/models/` — `cnn2d_both.pt` (checkpoint original do TCC) e
  `cnn2d_trained.pt` (fine-tuning desta sessão, **com `norm_mu`/`norm_sd` embutidos**).
  `config.MODEL_FILES` aponta para o que está em uso.

## Rótulos

`AI_LABELS = {0: rest, 1: left, 2: right}`. Código no nome do CSV →
`CODE_TO_AI = {RE:0, LH:1, RH:2, BEO:0}` (BEO = baseline, conta como rest).

## Convenções e decisões importantes

- **Normalização (z-score):** `mu/sd` por canal são calculados **só no conjunto de treino**,
  aplicados a treino/val e **salvos no checkpoint**. Na inferência, `normalize(model, X)` usa
  essa MESMA `mu/sd` → treino e inferência na mesma escala. Checkpoints antigos (sem stats)
  caem no z-score do próprio lote (`zscore_per_channel`).
- **Detrend LINEAR** (remove offset + inclinação/drift) é obrigatório e está em 3 pontos:
  captura (`preprocess_capture`, BrainFlow), leitura de CSV (`load_window_csv`, scipy) e
  épocas EDF (`mne.Epochs(detrend=1)`).
- **CSV salvo com 1 casa decimal** nos canais `_uV` (`save_window`).
- **Fine-tuning:** `TRAIN_FROM_CHECKPOINT=True` recarrega `cnn2d_both.pt`;
  `TRAIN_INCLUDE_CSV=True` inclui `recordings/`; salva em `TRAIN_OUT` (não sobrescreve o do TCC).

## Armadilhas (leia antes de reportar métricas)

- ⚠️ **As gravações de `recordings/` ESTÃO no treino** (e são oversampled, `TRAIN_CSV_OVERSAMPLE=8`).
  Classificá-las depois de treinar dá acurácia inflada (~97%) — é teste no treino, **não** é
  generalização. Para medir de verdade: capture um run novo e infira só nele.
- ⚠️ **Split de validação é estratificado por classe, mas não por sujeito** (`_stratified_split`).
  O `val_acc` é otimista para o caso de sujeito novo.
- Suas gravações são minoria vs ~1800 épocas do PhysioNet — por isso o oversample.

## Ambiente

- Windows, Python. Deps: numpy, torch (CPU), mne, pandas, scipy, brainflow, pyserial,
  opencv-python (cv2, opcional — só para as imagens-dica).
- OpenBCI Cyton no dongle USB = **250 Hz fixo** (`config.SERIAL_PORT`, ex. COM9).
- Treino roda na **CPU** (lento: ~10–20 min para 20 sujeitos × 20 épocas).
