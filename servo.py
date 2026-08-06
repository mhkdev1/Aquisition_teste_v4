# -*- coding: utf-8 -*-
"""
servo.py — Inferência CNN2D (1 época) + acionamento de servo via serial (ESP32)
===============================================================================
Reusa o modelo e o pré-processamento do `bci.py`; só o serial/servo é próprio
daqui. Menu interativo: escolhe sujeito, run, classe e índice de um EDF do
EEGBCI, classifica com a CNN2D do TCC e envia L/R/C para o ESP32.

    python servo.py

Os parâmetros (porta, baudrate, limiar, hold) ficam em config.py (seção SERVO).
"""

import os
import re
import csv
import time
from pathlib import Path

import numpy as np
import serial
import serial.tools.list_ports

import config as cfg
from bci import load_model, load_epochs_edf, normalize, predict, fit_batch


# =====================================================================
# ============   ÍNDICE DE EDF (sujeito -> run -> caminho)   ==========
# =====================================================================
_EDF_RE = re.compile(r"(S\d{3})R(\d{2})\.edf$", re.I)


def build_index():
    """{sujeito: {run: caminho}} de todos os EDF em cfg.EDF_DIR."""
    idx = {}
    for p in Path(cfg.EDF_DIR).rglob("*.edf"):
        m = _EDF_RE.search(p.name)
        if m:
            idx.setdefault(m[1], {})[int(m[2])] = str(p)
    return {s: dict(sorted(r.items())) for s, r in sorted(idx.items())}


# =====================================================================
# ============   SERIAL / SERVO (ESP32)   ============================
# =====================================================================
_EOL = {"CRLF": b"\r\n", "LF": b"\n", "CR": b"\r", "NONE": b""}


def choose_port():
    if cfg.SERVO_PORT:
        return cfg.SERVO_PORT
    ports = list(serial.tools.list_ports.comports())
    if not ports:
        raise SystemExit("Nenhuma porta serial encontrada.")
    for i, p in enumerate(ports):
        print(f"  [{i}] {p.device} ({p.description})")
    sel = input("Índice da porta (Enter=0): ").strip()
    return ports[int(sel) if sel else 0].device


def open_serial(port):
    ser = serial.Serial(port, cfg.SERVO_BAUDRATE, timeout=0.6, write_timeout=0.6)
    try:                                    # pulso DTR/RTS reinicia o ESP32
        ser.setDTR(False); ser.setRTS(False); time.sleep(0.2)
        ser.setDTR(True);  ser.setRTS(True)
    except Exception:
        pass
    ser.reset_input_buffer(); ser.reset_output_buffer()
    time.sleep(1.8)                         # espera o boot do ESP32
    return ser


def read_lines(ser, dur=0.6):
    t0, out = time.time(), []
    while time.time() - t0 < dur:
        line = ser.readline()
        if line:
            s = line.decode(errors="ignore").strip()
            if s:
                out.append(s)
    return out


def detect_eol(ser):
    """Descobre o terminador que o ESP32 responde (READY/PONG). Fallback: LF."""
    if any("READY" in ln for ln in read_lines(ser, 1.0)):
        return "LF"
    for eol, term in _EOL.items():
        ser.reset_input_buffer()
        ser.write(b"P" + term); ser.flush(); time.sleep(0.15)
        if any("PONG" in ln or "READY" in ln for ln in read_lines(ser)):
            print(f"EOL detectado: {eol}")
            return eol
    return "LF"


def send(ser, token, eol, wait_ms=150):
    ser.write(token + _EOL[eol]); ser.flush()
    time.sleep(wait_ms / 1000.0)
    rx = read_lines(ser)
    if rx:
        print("  serial:", " | ".join(rx))
    ok = any("angle=" in ln or "step=" in ln for ln in rx)
    print(f"  TX {token.decode(errors='ignore')} -> ok={ok}")
    return ok


def token_for(prob):
    """prob (2,) [left,right] -> (token, nome). Diferença baixa (dúvida) = centro/descanso."""
    tokens = {0: b"L", 1: b"R"}
    if float(abs(prob[0] - prob[1])) < cfg.REST_MARGIN:
        return b"C", "rest"
    k = int(prob.argmax())
    return tokens[k], cfg.AI_LABELS[k]


# =====================================================================
# ============   AÇÕES DO MENU   =====================================
# =====================================================================
def log_row(subj, run, cname, gidx, prob, decision, ok):
    path = os.path.join(cfg.OUTPUT_DIR, "servo_log.csv")
    os.makedirs(cfg.OUTPUT_DIR, exist_ok=True)
    new = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["subject", "run", "class_req", "epoch",
                        "p_rest", "p_left", "p_right", "decision", "serial_ok"])
        w.writerow([subj, f"R{run:02d}", cname, gidx,
                    f"{prob[0]:.4f}", f"{prob[1]:.4f}", f"{prob[2]:.4f}", decision, int(ok)])


def classify_and_drive(model, T, ser, eol, index):
    subj = input("Sujeito (ex.: S001 ou 1): ").strip().upper()
    subj = subj if subj.startswith("S") else f"S{int(subj):03d}"
    if subj not in index:
        print(f"  {subj} não encontrado."); return
    runs = index[subj]
    print("  runs:", " ".join(f"R{r:02d}" for r in runs))
    run = int(input("Run (ex.: 4): ").strip())
    if run not in runs:
        print("  run inexistente."); return

    out = load_epochs_edf(runs[run])
    if out is None:
        print("  sem épocas/canais neste EDF."); return
    X, y = out
    Xz = normalize(model, fit_batch(X, T))

    dist = {cfg.AI_LABELS[c]: int((y == c).sum()) for c in sorted(cfg.AI_LABELS)}
    print("  distribuição:", dist)

    cname = input(f"Classe {list(cfg.AI_LABELS.values())}: ").strip().lower()
    label = next((c for c, n in cfg.AI_LABELS.items() if n == cname), None)
    if label is None:
        print("  classe inválida."); return
    idxs = np.where(y == label)[0]
    if len(idxs) == 0:
        print("  sem épocas para esta classe."); return

    i_local = int(input(f"Índice 0..{len(idxs) - 1}: ").strip())
    if not 0 <= i_local < len(idxs):
        print("  índice fora do intervalo."); return
    gidx = int(idxs[i_local])

    _, prob = predict(model, Xz[gidx:gidx + 1])
    prob = prob[0]
    token, name = token_for(prob)
    probs = " ".join(f"{cfg.AI_LABELS[c]}={prob[c]:.3f}" for c in sorted(cfg.AI_LABELS))
    print(f"  {probs} | decisão={name}")

    ok = send(ser, token, eol)
    time.sleep(cfg.SERVO_HOLD_MS / 1000.0)
    if cfg.SERVO_CENTER_AFTER and token in (b"L", b"R"):
        send(ser, b"C", eol)
    log_row(subj, run, cname, gidx, prob, name, ok)


def serial_test(ser, eol):
    what = input("Enviar [L|R|C] (Enter=C): ").strip().upper()
    send(ser, {"L": b"L", "R": b"R"}.get(what, b"C"), eol)


# =====================================================================
# ============   MENU   ==============================================
# =====================================================================
def main():
    model, T = load_model(cfg.MODEL_NAME)
    print(f"Modelo: {cfg.MODEL_NAME} | janela {T} @ {cfg.AI_FS} Hz | canais {cfg.AI_CHANNELS}")

    index = build_index()
    if not index:
        raise SystemExit(f"Nenhum EDF em {cfg.EDF_DIR}.")

    port = choose_port()
    print(f"Serial: {port} @ {cfg.SERVO_BAUDRATE}")
    ser = open_serial(port)
    eol = detect_eol(ser)
    send(ser, b"3", eol, 120)               # configura passo (firmware ESP32)
    send(ser, b"C", eol, 120)               # centraliza

    try:
        while True:
            print("\n=== SERVO ===")
            print("  [1] classificar época e acionar servo")
            print("  [2] testar serial (L/R/C)")
            print("  [3] listar sujeitos/runs")
            print("  [4] sair")
            op = input("Opção: ").strip()
            if op == "1":
                try:
                    classify_and_drive(model, T, ser, eol, index)
                except (ValueError, IndexError) as e:
                    print(f"  entrada inválida ({e}).")
            elif op == "2":
                serial_test(ser, eol)
            elif op == "3":
                for s, runs in index.items():
                    print(f"  {s}: {' '.join(f'R{r:02d}' for r in runs)}")
            elif op == "4":
                break
            else:
                print("  opção inválida.")
    finally:
        try:
            ser.close()
        except Exception:
            pass
        print("Encerrado.")


if __name__ == "__main__":
    main()
