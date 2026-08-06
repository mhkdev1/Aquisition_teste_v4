# -*- coding: utf-8 -*-
"""Self-check da lógica pura de servo.py. Rode: python test_servo.py"""
import numpy as np
from servo import token_for, _EDF_RE


def test_token_for():
    assert token_for(np.array([0.85, 0.15])) == (b"L", "left")    # dif 0.70 -> esquerda
    assert token_for(np.array([0.15, 0.85])) == (b"R", "right")   # dif 0.70 -> direita
    assert token_for(np.array([0.55, 0.45]))[0] == b"C"           # dif 0.10 < REST_MARGIN -> centro


def test_edf_re():
    assert _EDF_RE.search("S001R04.edf").groups() == ("S001", "04")
    assert _EDF_RE.search("x/S109R14.EDF").group(1) == "S109"
    assert _EDF_RE.search("notes.txt") is None


if __name__ == "__main__":
    test_token_for()
    test_edf_re()
    print("ok")
