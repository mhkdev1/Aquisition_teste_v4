# -*- coding: utf-8 -*-
"""
config.py
=========
ARQUIVO ÚNICO DE CONFIGURAÇÃO do projeto de aquisição de Motor Imagery.

Aqui ficam APENAS os parâmetros. Toda a lógica de captura está em
`capture_motor_imagery.py`, que importa este arquivo.

Para mudar qualquer comportamento da captura, edite somente este arquivo.
"""

from brainflow.board_shim import BoardIds
from brainflow.data_filter import FilterTypes, DetrendOperations


# =====================================================================
# 1) HARDWARE / CONEXÃO COM A CYTON
# =====================================================================

# Porta serial do dongle da Cyton.
#   Windows: "COM3", "COM9"...   |   Linux/Raspberry: "/dev/ttyUSB0"
SERIAL_PORT = "COM9"

# Placa usada (Cyton = 8 canais @ 250 Hz).
# Para Cyton+Daisy (16 canais @ 125 Hz) troque por BoardIds.CYTON_DAISY_BOARD.value
BOARD_ID = BoardIds.CYTON_BOARD.value

# Taxa de amostragem (Hz).
#   None -> usa o padrão da placa (250 Hz na Cyton)
#   int  -> taxa desejada. Se diferente do padrão, o script envia o comando
#           de configuração para a placa.
#
# ATENÇÃO: na Cyton com dongle USB a taxa é FIXA em 250 Hz. As taxas maiores
# (500..16000) só funcionam com o WiFi Shield. Valores válidos da Cyton:
#   250, 500, 1000, 2000, 4000, 8000, 16000
SAMPLING_RATE = 250

# Comandos da Cyton para trocar a taxa de amostragem (efetivo só com WiFi Shield).
CYTON_SAMPLE_RATE_CMDS = {
    250: "~6", 500: "~5", 1000: "~4", 2000: "~3",
    4000: "~2", 8000: "~1", 16000: "~0",
}


# =====================================================================
# 2) CANAIS / MONTAGEM (10-20)
# =====================================================================
# Índice = posição dentro da lista de canais EEG do BrainFlow.
# Na Cyton os canais EEG são [1,2,3,4,5,6,7,8]; índice 0 -> canal físico 1.
# Ligue o eletrodo de cada nome ao canal físico correspondente.
#   C3 -> mão direita | C4 -> mão esquerda | Cz -> referência central
CHANNEL_MAP = {
    "C3": 0,   # canal físico 1
    "C4": 1,   # canal físico 2
    "Cz": 2,   # canal físico 3
}


# =====================================================================
# 3) JANELAS / TEMPOS DE EXECUÇÃO
# =====================================================================
WINDOW_SECONDS   = 4      # duração de gravação de CADA janela/trial (segundos)
BASELINE_SECONDS = 0      # baseline de olhos abertos (BEO). 0 = desliga (sessão MI só tem dir/esq)
CUE_SECONDS      = 0      # tempo de "prepare-se" (contagem regressiva) antes de gravar
INTER_TRIAL_SECONDS = 1   # pausa curta entre o fim de um trial e o cue do próximo
STABILIZE_SECONDS   = 2   # estabilização do stream logo após start_stream()


# =====================================================================
# 4) CLASSES / TAREFAS  (alternadas ALEATORIAMENTE)
# =====================================================================
# Cada classe tem:
#   code  -> sufixo no nome do arquivo / coluna 'label'
#   cue   -> texto sobreposto na imagem e impresso no terminal
#   image -> arquivo dentro de IMAGES_DIR (se faltar, gera um placeholder)
#   arrow -> dica do placeholder: "right", "left", "cross" ou None
# SESSÃO DE IMAGÉTICA MOTORA: apenas mão direita/esquerda IMAGINADAS (sem movimento
# real, sem descanso). O texto "IMAGINE" reforça que é para imaginar, não executar.
CLASSES = {
    "right_hand": {"code": "RH", "cue": "IMAGINE MAO DIREITA",  "image": "right_hand.png", "arrow": "right"},
    "left_hand":  {"code": "LH", "cue": "IMAGINE MAO ESQUERDA", "image": "left_hand.png",  "arrow": "left"},
}

# Quantas execuções (trials) de CADA classe por run.
# Total de trials por run = REPETITIONS_PER_CLASS * len(CLASSES).
# Ex.: 15 -> 30 trials por run (15 imagética mão direita + 15 imagética mão esquerda).
REPETITIONS_PER_CLASS = 15

# Quantos runs (sessões completas) executar em sequência.
NUM_RUNS = 1

# Semente do gerador aleatório.
#   None -> ordem diferente a cada execução
#   int  -> ordem reprodutível (útil para reproduzir um experimento)
RANDOM_SEED = None


# =====================================================================
# 5) PRÉ-PROCESSAMENTO
# =====================================================================
# Detrend é OBRIGATÓRIO no protocolo (remove offset/tendência linear da janela).
DETREND_OPERATION = DetrendOperations.LINEAR.value

# Filtro passa-banda (banda clássica de Motor Imagery: mu + beta = 8-30 Hz).
APPLY_BANDPASS    = False
BANDPASS_LOW_HZ   = 0.5
BANDPASS_HIGH_HZ  = 35.0
BANDPASS_ORDER    = 6
BANDPASS_TYPE     = FilterTypes.BUTTERWORTH_ZERO_PHASE.value  # sem deslocamento de fase
BANDPASS_RIPPLE   = 0.0   # usado só por filtros Chebyshev

# Filtro notch (rejeita rede elétrica). Brasil = 60 Hz, Europa = 50 Hz.
APPLY_NOTCH       = False
NOTCH_FREQ_HZ     = 60.0
NOTCH_WIDTH_HZ    = 2.0
NOTCH_ORDER       = 4
NOTCH_TYPE        = FilterTypes.BUTTERWORTH_ZERO_PHASE.value


# =====================================================================
# 6) IMAGENS / INTERFACE (dicas em tela cheia, igual ao repositório)
# =====================================================================
# Mostra imagens em tela cheia (cv2) durante o cue/gravação de cada trial.
# Requer opencv-python (cv2). Se False, usa apenas dicas em texto no terminal.
USE_IMAGES   = True
IMAGES_DIR   = "images"          # pasta com os PNG/JPG das dicas
FULLSCREEN   = True              # janela em tela cheia
WINDOW_NAME  = "Motor Imagery"   # título da janela cv2

# Imagens especiais (também caem para placeholder se o arquivo não existir).
BASELINE_IMAGE = "baseline.png"  # mostrada durante o baseline (BEO)
FIXATION_IMAGE = "fixation.png"  # cruz de fixação mostrada nas pausas entre trials


# =====================================================================
# 7) IDENTIFICAÇÃO E SAÍDA
# =====================================================================
SUBJECT_ID = "S001MI"      # sujeito + "MI" (imagética motora): identifica a sessão no nome dos arquivos
RUN_ID     = "R1"          # identificador base do run (R1, R2... incrementa por run)
OUTPUT_DIR = "recordings/imagetica"  # pasta da sessão de imagética motora (separada do movimento real)


# =====================================================================
# 8) IA / CLASSIFICAÇÃO  (modelos treinados no TCC)
# =====================================================================
# O PRÉ-PROCESSAMENTO DO TCC É O MANDANTE: estes valores devem bater com os
# usados no treino (notebook TCC_c3c4cz). A mesma cadeia é aplicada tanto aos
# EDF antigos (EEGBCI) quanto aos CSV capturados pela Cyton.
MODELS_DIR = "EEGMNE_out_TCC/models"
MODEL_NAME = "CNN2D"   # único modelo usado
MODEL_FILES = {
    "CNN2D": "cnn2d_lr.pt",   # modelo 2 classes (esq/dir); gerado pelo train (TRAIN_OUT)
}

# Cadeia de pré-processamento da IA (idêntica ao TCC).
AI_CHANNELS = ["C3", "C4", "Cz"]   # canais e ordem usados no treino
AI_FS       = 128                  # Hz da IA -> downsampling dos 250 Hz da Cyton
AI_NOTCH    = 60.0                 # notch (rede elétrica)
AI_BANDPASS = (0.5, 35.0)          # passa-banda FIR (firwin)
AI_TMIN     = -1.0                 # janela do epoch (s) -> 5 s = 641 amostras @128
AI_TMAX     = 4.0
# 2 classes: apenas esquerda/direita. A rede dá SÓ p_left/p_right (sem "descanso").
AI_LABELS   = {0: "left", 1: "right"}
# Usado APENAS pelo servo.py: centraliza o servo físico quando |p_left - p_right| < REST_MARGIN.
REST_MARGIN = 0.20

# Mapeia o código do CSV capturado -> rótulo da IA. RE/BEO (descanso) ficam de fora.
CODE_TO_AI  = {"LH": 0, "RH": 1}

# Reflect-padding (s) aplicado ANTES dos filtros nas janelas curtas capturadas,
# para o FIR de 0.5 Hz não distorcer a borda (depois é recortado).
CSV_FILTER_PAD_SECONDS = 4.0

# ---- Dataset EDF antigo (o que a IA já classificava) ----
EDF_DIR      = "EEGMNE"                 # raiz onde estão os .edf
EDF_SUBJECTS = [1]                      # sujeitos para o teste de classificação
EDF_RUNS     = [4, 8, 12]              # runs de imagética de mão (T1=left, T2=right)


# =====================================================================
# 9) TREINO  (combinado: EDF do EEGBCI + seus CSVs capturados)
# =====================================================================
# Sujeitos EDF usados no TREINO (há 1..109 disponíveis em EEGMNE/).
# ATENÇÃO: sem GPU (CPU), comece pequeno — cada sujeito adiciona ~90 épocas.
TRAIN_SUBJECTS = list(range(1, 21))        # 20 sujeitos (~1800 épocas)
TRAIN_RUNS     = [3, 4, 7, 8, 11, 12]      # runs de mão (T1=esq, T2=dir); o rest (T0) é descartado
TRAIN_INCLUDE_CSV = True                   # inclui os CSV de TRAIN_CSV_DIR (movimento + imagética)
TRAIN_CSV_DIR = "recordings"               # busca recursiva: pega o movimento E recordings/imagetica
TRAIN_FROM_CHECKPOINT = False              # False = treina DO ZERO (ignora TRAIN_INIT_CKPT)
TRAIN_INIT_CKPT = "EEGMNE_out_TCC/models/cnn2d_trained.pt"  # checkpoint de partida (3 classes ok)

TRAIN_EPOCHS    = 30
TRAIN_BATCH     = 64
TRAIN_LR        = 5e-4                      # reduzido (era 1e-3): treino do zero mais longo, mais estável
TRAIN_VAL_SPLIT = 0.2                       # fração para validação (split estratificado)
TRAIN_CLASS_WEIGHTS = True                  # pondera classes por frequência inversa
TRAIN_SEED      = 42
# Onde salvar o modelo treinado (2 classes; nome novo p/ o modelo treinado do zero).
TRAIN_OUT       = "EEGMNE_out_TCC/models/cnn2d_lr_scratch.pt"

# ---- Data augmentation (aplicado SÓ no conjunto de treino, on-the-fly) ----
TRAIN_AUGMENT        = True
AUG_PROB             = 0.5          # prob. de aplicar CADA transformação por amostra
AUG_NOISE_STD        = 0.10        # ruído gaussiano (em unidades de z-score)
AUG_SCALE_RANGE      = (0.9, 1.1)  # escala de amplitude aleatória por trial
AUG_SHIFT_MAX        = 16          # deslocamento temporal máx. em amostras (@128 Hz ~125 ms)
# Repete suas janelas CSV no treino (1 = não repete). Útil porque são minoria;
# com augmentation cada cópia fica diferente.
TRAIN_CSV_OVERSAMPLE = 8


# =====================================================================
# 10) SERVO / SERIAL (ESP32)  — usado por servo.py
# =====================================================================
# Porta serial do ESP32 que aciona o servo.
#   "" -> lista as portas e pergunta qual usar ao iniciar
SERVO_PORT         = ""
SERVO_BAUDRATE     = 115200
# (O centro-por-dúvida do servo usa o REST_MARGIN da seção 8.)
# Tempo (ms) que o servo segura a posição após o comando.
SERVO_HOLD_MS      = 800
# Recentralizar automaticamente depois de um comando L/R.
SERVO_CENTER_AFTER = False
