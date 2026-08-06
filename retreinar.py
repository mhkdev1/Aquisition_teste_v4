# -*- coding: utf-8 -*-
"""
retreinar.py — recarrega o checkpoint e continua o treino com seus CSVs.
Equivale a `python bci.py train`. Configure o treino em config.py (seção 9):
    TRAIN_FROM_CHECKPOINT = True   -> continua do cnn2d_both.pt
    TRAIN_INCLUDE_CSV     = True   -> inclui suas janelas de recordings/

    python retreinar.py
"""
from bci import cmd_train

if __name__ == "__main__":
    cmd_train(None)
