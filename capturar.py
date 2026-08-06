# -*- coding: utf-8 -*-
"""
capturar.py — grava as janelas da OpenBCI (SÓ captura, não treina nem infere).
Equivale a `python bci.py capture`. Parâmetros ficam em config.py.

    python capturar.py
"""
from bci import cmd_capture

if __name__ == "__main__":
    cmd_capture(None)
