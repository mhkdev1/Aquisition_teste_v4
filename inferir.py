# -*- coding: utf-8 -*-
"""
inferir.py — classifica os dados capturados (ou os EDF antigos). Não treina.
Equivale a `python bci.py classify`.

    python inferir.py                # CSVs em recordings/
    python inferir.py --edf          # EDF antigos (EEGBCI)
    python inferir.py caminho.csv    # alvo específico
"""
import argparse
from bci import cmd_classify

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Classifica CSV capturados ou EDF antigos")
    ap.add_argument("paths", nargs="*", help="arquivos/pastas (vazio = recordings/)")
    ap.add_argument("--edf", action="store_true", help="classifica os EDF antigos (EEGBCI)")
    cmd_classify(ap.parse_args())
