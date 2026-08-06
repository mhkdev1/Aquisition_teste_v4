# -*- coding: utf-8 -*-
"""
bci.py  —  Aquisição + Classificação de Motor Imagery (Cyton / BrainFlow + IA do TCC)
=====================================================================================
Arquivo único com 3 subcomandos. Só `config.py` (parâmetros) e `plot_channels.py`
(gráfico) ficam separados.

    python bci.py capture     # grava janelas de 4 s da Cyton (mão dir/esq/descanso)
    python bci.py images      # (re)gera as imagens-dica em IMAGES_DIR
    python bci.py classify     # classifica os CSV capturados com a IA do TCC
    python bci.py classify --edf            # classifica os EDF antigos (EEGBCI)
    python bci.py classify <arquivo|pasta>  # classifica alvos específicos

CLASSIFICAÇÃO — o pré-processamento do TCC é o MANDANTE e é idêntico para os dois
mundos (notch 60 -> bandpass 0.5-35 FIR -> referência média -> resample 128 Hz ->
janela 5 s/641 -> detrend linear -> z-score por canal):
  * EDF antigos: mesma cadeia do notebook (a IA continua classificando o que já
    classificava);
  * CSV capturados @250 Hz: a MESMA cadeia, com downsampling 250->128 Hz e ajuste
    de comprimento para 641 amostras.

Todos os parâmetros vêm de config.py.
"""

import os
import csv
import sys
import time
import glob
import random
import argparse
from datetime import datetime

import numpy as np

import config as cfg

try:
    import cv2
    _CV2 = True
except Exception:
    _CV2 = False

try:
    import torch
    from torch import nn
    _TORCH = True
except Exception:
    _TORCH = False


# =====================================================================
# ============   MODELOS (idênticos ao notebook do TCC)   =============
# =====================================================================
if _TORCH:

    class StandardCNN2D(nn.Module):
        def __init__(self, n_chans, n_classes, input_window_samples):
            super().__init__()
            self._reshape = lambda x: x.unsqueeze(1)
            self.block = nn.Sequential(
                nn.Conv2d(1, 16, (1, 15), padding=(0, 7), bias=False),
                nn.BatchNorm2d(16), nn.ReLU(),
                nn.Conv2d(16, 32, (n_chans, 1), bias=False),
                nn.BatchNorm2d(32), nn.ReLU(),
                nn.MaxPool2d((1, 4)),
                nn.Conv2d(32, 64, (1, 15), padding=(0, 7), bias=False),
                nn.BatchNorm2d(64), nn.ReLU(),
            )
            out_w = max(1, input_window_samples // 16)
            self.tail_pool = nn.AdaptiveAvgPool2d((1, out_w))
            with torch.no_grad():
                dummy = torch.zeros(2, n_chans, input_window_samples)
                out = self.tail_pool(self.block(self._reshape(dummy)))
                n_flat = out.shape[1] * out.shape[2] * out.shape[3]
            self.cls = nn.Sequential(nn.Dropout(0.5), nn.Linear(n_flat, n_classes))

        def forward(self, x):
            x = self.tail_pool(self.block(self._reshape(x)))
            return self.cls(torch.flatten(x, 1))

    NAME2CLASS = {
        "CNN2D": StandardCNN2D, "StandardCNN2D": StandardCNN2D,
    }


# =====================================================================
# ============   PRÉ-PROCESSAMENTO DA IA (cadeia do TCC)   ============
# =====================================================================
def _clamp_annotations(raw):
    """Remove anotações fora do range (igual ao notebook)."""
    to_rm = []
    for i, (o, d) in enumerate(zip(raw.annotations.onset, raw.annotations.duration)):
        if (o < 0 and o + d <= 0) or o >= raw.times[-1]:
            to_rm.append(i)
    if to_rm:
        keep = [i for i in range(len(raw.annotations)) if i not in to_rm]
        raw.set_annotations(raw.annotations[keep])


def _filter_chain(raw):
    """notch -> bandpass FIR -> referência média -> resample p/ AI_FS."""
    raw.notch_filter(cfg.AI_NOTCH, picks="all", verbose=False)
    raw.filter(cfg.AI_BANDPASS[0], cfg.AI_BANDPASS[1], picks="all",
               fir_design="firwin", skip_by_annotation="edge", verbose=False)
    raw.set_eeg_reference("average", verbose=False)
    if float(raw.info["sfreq"]) != float(cfg.AI_FS):
        raw.resample(cfg.AI_FS, npad="auto", verbose=False)


def compute_norm(X):
    """Estatística z-score por canal do lote. Aceita (C,T) ou (n,C,T) -> (mu, sd) (1,C,1)."""
    if X.ndim == 2:
        X = X[None]
    mu = X.mean(axis=(0, 2), keepdims=True).astype(np.float32)
    sd = (X.std(axis=(0, 2), keepdims=True) + 1e-8).astype(np.float32)
    return mu, sd


def apply_norm(X, mu, sd):
    """Aplica z-score por canal com a estatística dada. Aceita (C,T) ou (n,C,T)."""
    if X.ndim == 2:
        X = X[None]
    return ((X - mu) / sd).astype(np.float32)


def zscore_per_channel(X):
    """z-score usando a estatística do próprio lote (fallback p/ checkpoints antigos)."""
    return apply_norm(X, *compute_norm(X))


def fit_length(x, target):
    """Ajusta (C,L) -> (C,target). Mantém o fim (tarefa) e completa o início."""
    C, L = x.shape
    if L == target:
        return x
    if L > target:
        return x[:, L - target:]
    pad = target - L
    mode = "reflect" if pad < L else "edge"
    return np.pad(x, ((0, 0), (pad, 0)), mode=mode)


def load_epochs_edf(edf_path):
    """EDF -> (X(n,C,641), y(n,)) com a cadeia exata do TCC."""
    import mne, gc, warnings
    mne.set_log_level("ERROR")
    warnings.filterwarnings("ignore", category=RuntimeWarning)

    raw = mne.io.read_raw_edf(edf_path, preload=False, verbose=False)
    mne.datasets.eegbci.standardize(raw)
    raw.set_montage("standard_1005", on_missing="ignore")

    eeg = [raw.ch_names[i] for i in mne.pick_types(raw.info, eeg=True)]
    name_map = {c.lower(): c for c in eeg}
    sel = [name_map[n.lower()] for n in cfg.AI_CHANNELS if n.lower() in name_map]
    if not sel:
        return None
    raw.pick_channels(sel, ordered=True)
    raw.load_data()
    _clamp_annotations(raw)
    _filter_chain(raw)

    event_id, label_map = {"T1": 1, "T2": 2}, {1: 0, 2: 1}   # T1=esq->0, T2=dir->1 (T0/rest fora)
    events, _ = mne.events_from_annotations(raw, event_id=event_id, verbose=False)
    if len(events) == 0:
        return None
    epochs = mne.Epochs(raw, events, event_id=event_id, tmin=cfg.AI_TMIN, tmax=cfg.AI_TMAX,
                        baseline=(None, 0.0), preload=True, detrend=1,
                        reject_by_annotation=True, verbose=False)
    X = epochs.get_data().astype(np.float32)
    y = np.array([label_map[int(c)] for c in epochs.events[:, 2]], dtype=np.int64)
    del raw, epochs; gc.collect()
    return X, y


def load_window_csv(csv_path, target_len):
    """CSV capturado @250 Hz -> (C,target_len) com a MESMA cadeia do TCC."""
    import mne
    import pandas as pd
    from scipy.signal import detrend
    mne.set_log_level("ERROR")

    df = pd.read_csv(csv_path)
    cols = [f"{c}_uV" for c in cfg.AI_CHANNELS]
    sig = df[cols].to_numpy().T.astype(np.float64) * 1e-6   # uV -> V
    fs = float(cfg.SAMPLING_RATE or 250)

    # reflect-pad p/ o FIR de 0.5 Hz não distorcer a borda da janela curta
    pad = int(cfg.CSV_FILTER_PAD_SECONDS * fs)
    padded = np.pad(sig, ((0, 0), (pad, pad)), mode="reflect")

    info = mne.create_info(list(cfg.AI_CHANNELS), fs, "eeg")
    raw = mne.io.RawArray(padded, info, verbose=False)
    raw.set_montage("standard_1005", on_missing="ignore")
    _filter_chain(raw)

    x = raw.get_data()
    pad_r = int(round(pad * cfg.AI_FS / fs))
    x = x[:, pad_r:-pad_r] if pad_r > 0 else x          # remove o padding
    x = detrend(x, axis=1, type="linear")               # detrend linear (= TCC)
    return fit_length(x.astype(np.float32), target_len)


# =====================================================================
# ============   CLASSIFICAÇÃO   ======================================
# =====================================================================
def load_model(name):
    if not _TORCH:
        sys.exit("PyTorch não instalado: pip install torch")
    path = os.path.join(cfg.MODELS_DIR, cfg.MODEL_FILES[name])
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = NAME2CLASS[ck["model_name"]](ck["n_chans"], ck["n_classes"], ck["input_window_samples"])
    model.load_state_dict(ck["state_dict"])
    model.eval()
    model.norm = (ck.get("norm_mu"), ck.get("norm_sd"))   # None em checkpoints antigos
    return model, int(ck["input_window_samples"])


def normalize(model, X):
    """Normaliza X para o modelo: usa a estatística salva no checkpoint (mesma escala do
    treino); se não houver (checkpoints antigos), cai no z-score do próprio lote."""
    mu, sd = getattr(model, "norm", (None, None))
    return apply_norm(X, mu, sd) if mu is not None else zscore_per_channel(X)


def predict(model, X):
    """X (n,C,T) já normalizado -> (pred(n,), prob(n,n_classes))."""
    with torch.no_grad():
        prob = torch.softmax(model(torch.from_numpy(X).float()), dim=1).numpy()
    return prob.argmax(1), prob


def _find_edfs(paths):
    from pathlib import Path
    if paths:
        out = []
        for p in paths:
            out += glob.glob(p) if any(c in p for c in "*?") else [p]
        return [p for p in out if p.lower().endswith(".edf")]
    base = Path(cfg.EDF_DIR)
    files = []
    for s in cfg.EDF_SUBJECTS:
        for r in cfg.EDF_RUNS:
            files += [str(p) for p in base.rglob(f"S{s:03d}R{r:02d}.[eE][dD][fF]")]
    return sorted(set(files))


def _find_csvs(paths):
    if not paths:
        paths = [cfg.OUTPUT_DIR]
    out = []
    for p in paths:
        if os.path.isdir(p):
            out += glob.glob(os.path.join(p, "**", "*.csv"), recursive=True)
        elif any(c in p for c in "*?"):
            out += glob.glob(p, recursive=True)
        else:
            out.append(p)
    # ignora os logs de rótulos
    return sorted(f for f in out if f.lower().endswith(".csv") and "_labels" not in os.path.basename(f))


def _code_from_name(fname):
    for code in cfg.CODE_TO_AI:
        if f"_{code}_" in fname or fname.endswith(f"_{code}.csv"):
            return code
    return None


def cmd_classify(args):
    model, T = load_model(cfg.MODEL_NAME)
    labels = cfg.AI_LABELS
    print(f"Modelo: {cfg.MODEL_NAME}  | janela IA: {T} amostras @ {cfg.AI_FS} Hz "
          f"| canais {cfg.AI_CHANNELS}")
    print("=" * 64)

    if args.edf or any(str(p).lower().endswith(".edf") for p in args.paths):
        # -------- EDF antigos --------
        files = _find_edfs(args.paths)
        if not files:
            sys.exit(f"Nenhum EDF encontrado (EDF_DIR={cfg.EDF_DIR}, runs={cfg.EDF_RUNS}).")
        allX, ally = [], []
        for f in files:
            out = load_epochs_edf(f)
            if out is None:
                print(f"  [skip] {os.path.basename(f)} (sem épocas/canais)")
                continue
            X, y = out
            allX.append(fit_batch(X, T)); ally.append(y)
            print(f"  {os.path.basename(f)}: {len(y)} épocas")
        if not allX:
            sys.exit("Nenhuma época válida nos EDF.")
        X = normalize(model, np.concatenate(allX))
        y = np.concatenate(ally)
        pred, _ = predict(model, X)
        acc = float((pred == y).mean())
        print("-" * 64)
        print(f"EDF: {len(y)} épocas | acurácia = {acc*100:.1f}%")
        _print_confusion(y, pred, labels)
    else:
        # -------- CSV capturados --------
        files = _find_csvs(args.paths)
        if not files:
            sys.exit(f"Nenhum CSV encontrado em {args.paths or [cfg.OUTPUT_DIR]}.")
        correct = total = 0
        for f in files:
            x = load_window_csv(f, T)
            X = normalize(model, x)
            pred, prob = predict(model, X)
            p = int(pred[0])
            probs = ", ".join(f"{labels[i]}={prob[0, i]:.2f}" for i in sorted(labels))
            code = _code_from_name(os.path.basename(f))
            tag = ""
            if code is not None:
                true = cfg.CODE_TO_AI[code]
                ok = (true == p)
                correct += ok; total += 1
                tag = f" | real={labels[true]} {'OK' if ok else 'X'}"
            print(f"  {os.path.basename(f):28s} -> {labels[p]:5s} ({probs}){tag}")
        print("-" * 64)
        if total:
            print(f"CSV: {total} janelas rotuladas | acurácia = {correct/total*100:.1f}%")
        else:
            print(f"CSV: {len(files)} janelas classificadas (sem rótulo p/ comparar).")


def fit_batch(X, T):
    """Ajusta um lote (n,C,L) para (n,C,T)."""
    if X.shape[2] == T:
        return X
    return np.stack([fit_length(x, T) for x in X])


def _print_confusion(y, pred, labels):
    k = len(labels)
    cm = np.zeros((k, k), dtype=int)
    for t, p in zip(y, pred):
        cm[t, p] += 1
    names = [labels[i] for i in range(k)]
    print("matriz de confusão (linha=real, col=predito):")
    print("        " + " ".join(f"{n:>6s}" for n in names))
    for i in range(k):
        print(f"  {names[i]:>5s} " + " ".join(f"{cm[i, j]:6d}" for j in range(k)))


# =====================================================================
# ============   TREINO (combinado: EDF + CSVs capturados)   ==========
# =====================================================================
def _stratified_split(y, val_frac, seed):
    """Índices de treino/val balanceados por classe."""
    rng = np.random.default_rng(seed)
    tr, va = [], []
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * val_frac)))
        va.extend(idx[:n_val]); tr.extend(idx[n_val:])
    rng.shuffle(tr); rng.shuffle(va)
    return np.array(tr), np.array(va)


def _edf_cache_path(T):
    """Nome do cache .npz do EDF, dependente dos parâmetros que mudam o conteúdo."""
    import hashlib
    sig = repr((sorted(cfg.TRAIN_SUBJECTS), list(cfg.TRAIN_RUNS), T, list(cfg.AI_CHANNELS),
                cfg.AI_FS, cfg.AI_NOTCH, tuple(cfg.AI_BANDPASS), cfg.AI_TMIN, cfg.AI_TMAX))
    return os.path.join("reports", f".edf_cache_{hashlib.md5(sig.encode()).hexdigest()[:10]}.npz")


def _build_dataset(T):
    """(X, y, origin, T). origin: 0=EDF, 1=movimento, 2=imagética.
    ponytail: EDF (estático e caro de filtrar) fica em cache .npz; CSVs são sempre relidos."""
    from pathlib import Path
    Xs, ys, origins = [], [], []

    # ---- EDF (EEGBCI) — com cache p/ acelerar re-treinos ----
    cache = _edf_cache_path(T)
    if os.path.exists(cache):
        d = np.load(cache)
        Xe, ye = d["X"].astype(np.float32), d["y"].astype(np.int64)
        if T is None:
            T = Xe.shape[2]
        print(f"EDF: cache {os.path.basename(cache)} ({len(ye)} épocas)")
    else:
        base = Path(cfg.EDF_DIR)
        edfs = sorted({str(p) for s in cfg.TRAIN_SUBJECTS for r in cfg.TRAIN_RUNS
                       for p in base.rglob(f"S{s:03d}R{r:02d}.[eE][dD][fF]")})
        print(f"EDF: {len(edfs)} arquivos ({len(cfg.TRAIN_SUBJECTS)} sujeitos x {len(cfg.TRAIN_RUNS)} runs)")
        Xe_l, ye_l = [], []
        for i, f in enumerate(edfs, 1):
            out = load_epochs_edf(f)
            if out is None:
                continue
            Xi, yi = out
            if T is None:
                T = Xi.shape[2]
            Xe_l.append(fit_batch(Xi, T)); ye_l.append(yi)
            if i % 20 == 0 or i == len(edfs):
                print(f"  ...{i}/{len(edfs)} EDFs processados")
        Xe = np.concatenate(Xe_l).astype(np.float32) if Xe_l else np.zeros((0, len(cfg.AI_CHANNELS), T or 641), np.float32)
        ye = np.concatenate(ye_l).astype(np.int64) if ye_l else np.zeros(0, np.int64)
        os.makedirs("reports", exist_ok=True)
        np.savez(cache, X=Xe, y=ye)
    if len(ye):
        Xs.append(Xe); ys.append(ye); origins.append(np.zeros(len(ye), np.int64))

    # ---- CSVs capturados (1 = movimento, 2 = imagética, detectado pela pasta) ----
    n_mov = n_imag = 0
    if cfg.TRAIN_INCLUDE_CSV:
        for f in _find_csvs([cfg.TRAIN_CSV_DIR]):
            code = _code_from_name(os.path.basename(f))
            if code is None:
                continue
            x = load_window_csv(f, T or 641)
            g = 2 if "imagetica" in f.replace("\\", "/").lower() else 1
            Xs.append(x[None]); ys.append(np.array([cfg.CODE_TO_AI[code]], np.int64))
            origins.append(np.array([g], np.int64))
            n_mov += (g == 1); n_imag += (g == 2)
    print(f"CSV incluídos: {n_mov} movimento + {n_imag} imagética")

    if not Xs:
        sys.exit("Nenhum dado para treinar (verifique TRAIN_SUBJECTS / recordings).")
    X = np.concatenate(Xs).astype(np.float32)
    y = np.concatenate(ys).astype(np.int64)
    origin = np.concatenate(origins).astype(np.int64)
    return X, y, origin, (T or X.shape[2])   # cru; normalização é feita no cmd_train


def _augment(x):
    """Augmentation on-the-fly de uma janela (C,T) já em z-score (só no treino)."""
    if random.random() < cfg.AUG_PROB:                      # escala de amplitude
        x = x * random.uniform(*cfg.AUG_SCALE_RANGE)
    if cfg.AUG_SHIFT_MAX > 0 and random.random() < cfg.AUG_PROB:   # deslocamento temporal
        x = torch.roll(x, shifts=random.randint(-cfg.AUG_SHIFT_MAX, cfg.AUG_SHIFT_MAX), dims=-1)
    if cfg.AUG_NOISE_STD > 0 and random.random() < cfg.AUG_PROB:   # ruído gaussiano
        x = x + torch.randn_like(x) * cfg.AUG_NOISE_STD
    return x


GROUPS = {0: "original (EDF)", 1: "movimento", 2: "imagetica"}


def _latest_2class_ckpt():
    """Checkpoint 2-classes (cnn2d_lr*.pt) mais recente e válido, ou None."""
    for p in reversed(sorted(glob.glob(os.path.join(cfg.MODELS_DIR, "cnn2d_lr*.pt")), key=os.path.getmtime)):
        try:
            if int(torch.load(p, map_location="cpu", weights_only=False).get("n_classes", 0)) == len(cfg.AI_LABELS):
                return p
        except Exception:
            pass
    return None


def _save_curves(history, path):
    """Uma figura, dois painéis: acurácia e loss (treino vs val) por época -> lê over/underfitting."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ep = [h[0] for h in history]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(12, 4))
    a1.plot(ep, [h[2] for h in history], "-o", ms=3, label="treino")
    a1.plot(ep, [h[4] for h in history], "-o", ms=3, label="validação")
    a1.set(title="Acurácia vs época", xlabel="época", ylabel="acurácia"); a1.legend(); a1.grid(alpha=.3)
    a2.plot(ep, [h[1] for h in history], "-o", ms=3, label="treino")
    a2.plot(ep, [h[3] for h in history], "-o", ms=3, label="validação")
    a2.set(title="Loss vs época", xlabel="época", ylabel="loss"); a2.legend(); a2.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def _write_inference_csv(path, va, origin, y, prob):
    """Toda inferência da validação: só probabilidades esquerda/direita + decisão (argmax)."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["idx", "grupo", "classe_real", "p_left", "p_right", "decisao"])
        for i in range(len(va)):
            pl, pr = float(prob[i, 0]), float(prob[i, 1])
            w.writerow([int(va[i]), GROUPS[int(origin[va[i]])], cfg.AI_LABELS[int(y[va[i]])],
                        f"{pl:.4f}", f"{pr:.4f}", cfg.AI_LABELS[int(pl < pr)]])


def _write_report(path, m):
    """Relatório em markdown, linguagem acessível (a skill /humanize não está neste ambiente)."""
    L = []
    L.append(f"# Relatório de treino — modelo esquerda/direita (2 classes)\n")
    L.append(f"_Gerado em {m['ts_human']}._\n")
    L.append("## Resumo")
    L.append(f"- Acurácia de validação **unificada**: **{m['acc_all']*100:.1f}%** (melhor época: {m['best_ep']}/{m['epochs']})")
    L.append(f"- Amostras: {m['n_total']} no total — {m['n_tr']} de treino, {m['n_val']} de validação")
    L.append(f"- Modelo salvo: `{m['stamped']}` (cópia p/ inferência em `{m['canonical']}`)\n")
    L.append("## Composição dos dados (por origem)")
    L.append("| origem | amostras |\n|---|---|")
    L += [f"| {n} | {q} |" for n, q in m["comp"]]
    L.append("\n## Acurácia por grupo (validação — só a separação esquerda/direita)")
    L.append("| grupo | amostras (val) | acurácia |\n|---|---|---|")
    L += [f"| {n} | {q} | {a*100:.1f}% |" for n, q, a in m["por_grupo"]]
    L.append(f"| **unificado** | {m['n_val']} | **{m['acc_all']*100:.1f}%** |")
    L.append("\n## Overfitting / underfitting")
    L.append(m["fit_note"] + "\n")
    L.append("## Arquivos gerados")
    L.append(f"- Curvas de treino: `{m['curves']}`")
    L.append(f"- Inferências da validação (CSV): `{m['infer_csv']}`")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L))


def cmd_train(_args):
    if not _TORCH:
        sys.exit("PyTorch não instalado: pip install torch")
    from torch.utils.data import DataLoader
    torch.manual_seed(cfg.TRAIN_SEED)

    # (1) partida: 2-classes mais recente; senão o base 3-classes (reusa conv); senão do zero
    T, init_sd, init_from = None, None, None
    if cfg.TRAIN_FROM_CHECKPOINT:
        init_from = _latest_2class_ckpt() or cfg.TRAIN_INIT_CKPT
        if init_from and os.path.exists(init_from):
            ick = torch.load(init_from, map_location="cpu", weights_only=False)
            T, init_sd = int(ick["input_window_samples"]), ick["state_dict"]
        else:
            print("Nenhum checkpoint válido; treino do zero."); init_from = None

    print("=" * 64)
    X, y, origin, T = _build_dataset(T)
    counts = np.bincount(y, minlength=len(cfg.AI_LABELS))
    comp = [(GROUPS[g], int((origin == g).sum())) for g in sorted(GROUPS) if (origin == g).any()]
    print(f"Dataset: {len(y)} amostras | por classe "
          f"{ {cfg.AI_LABELS[i]: int(counts[i]) for i in range(len(counts))} } | T={T}")

    # (2) split respeitando classe E origem -> métricas separadas por grupo
    tr, va = _stratified_split(origin * 10 + y, cfg.TRAIN_VAL_SPLIT, cfg.TRAIN_SEED)

    mu, sd = compute_norm(X[tr])          # z-score só no treino; salvo no checkpoint
    X = apply_norm(X, mu, sd)

    if cfg.TRAIN_CSV_OVERSAMPLE > 1:       # oversample das capturas (movimento+imagética, minoria)
        csv_tr = tr[origin[tr] >= 1]
        if len(csv_tr):
            tr = np.concatenate([tr] + [csv_tr] * (cfg.TRAIN_CSV_OVERSAMPLE - 1))
            np.random.default_rng(cfg.TRAIN_SEED).shuffle(tr)
            print(f"CSV oversample x{cfg.TRAIN_CSV_OVERSAMPLE}: +{len(csv_tr)*(cfg.TRAIN_CSV_OVERSAMPLE-1)} treino")

    class AugDataset(torch.utils.data.Dataset):
        def __init__(self, X, y):
            self.X, self.y = torch.from_numpy(X), torch.from_numpy(y)

        def __len__(self):
            return len(self.y)

        def __getitem__(self, i):
            x = self.X[i]
            return (_augment(x.clone()) if cfg.TRAIN_AUGMENT else x), self.y[i]

    Xv, yv = torch.from_numpy(X[va]), torch.from_numpy(y[va])
    train_dl = DataLoader(AugDataset(X[tr], y[tr]), batch_size=cfg.TRAIN_BATCH, shuffle=True)

    model = StandardCNN2D(len(cfg.AI_CHANNELS), len(cfg.AI_LABELS), T)
    if init_sd is not None:
        msd = model.state_dict()
        keep = {k: v for k, v in init_sd.items() if k in msd and v.shape == msd[k].shape}
        model.load_state_dict(keep, strict=False)   # reusa conv/bn; cabeça de N classes reinicia
        print(f"Init de {os.path.basename(init_from)}: {len(keep)}/{len(msd)} tensores reaproveitados; "
              f"cabeça de {len(cfg.AI_LABELS)} classes nova")

    weight = None
    if cfg.TRAIN_CLASS_WEIGHTS:
        w = counts.sum() / np.clip(counts, 1, None)
        weight = torch.tensor(w / w.sum() * len(w), dtype=torch.float32)
    loss_fn = nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.TRAIN_LR)

    print(f"Treinando {cfg.TRAIN_EPOCHS} épocas (CPU) | treino={len(tr)} val={len(va)}")
    print("-" * 64)
    history = []                           # (ep, tr_loss, tr_acc, val_loss, val_acc)
    best_acc, best_ep, best_state = 0.0, 0, None
    for ep in range(1, cfg.TRAIN_EPOCHS + 1):
        model.train()
        tot, ok_tr, n_tr = 0.0, 0, 0
        for xb, yb in train_dl:
            opt.zero_grad()
            logits = model(xb)
            loss = loss_fn(logits, yb)
            loss.backward(); opt.step()
            tot += loss.item() * len(xb)
            ok_tr += int((logits.argmax(1) == yb).sum()); n_tr += len(xb)
        model.eval()
        with torch.no_grad():
            vlogits = model(Xv)
            vloss = float(loss_fn(vlogits, yv))
            vacc = float((vlogits.argmax(1) == yv).float().mean())
        history.append((ep, tot / n_tr, ok_tr / n_tr, vloss, vacc))
        print(f"  época {ep:2d}/{cfg.TRAIN_EPOCHS} | loss {tot/n_tr:.4f} | tr_acc {ok_tr/n_tr*100:.1f}% "
              f"| val_loss {vloss:.4f} | val_acc {vacc*100:.1f}%")
        if vacc >= best_acc:
            best_acc, best_ep = vacc, ep
            best_state = {k: v.clone() for k, v in model.state_dict().items()}

    # (4) avaliação final com o melhor modelo: por grupo, unificada e regra de descanso
    model.load_state_dict(best_state); model.eval()
    pred_v, prob_v = predict(model, X[va])
    yv_np, origin_v = y[va], origin[va]
    por_grupo = [(GROUPS[g], int((origin_v == g).sum()),
                  float((pred_v[origin_v == g] == yv_np[origin_v == g]).mean()))
                 for g in sorted(GROUPS) if (origin_v == g).any()]
    acc_all = float((pred_v == yv_np).mean())

    # (5,6) artefatos numa pasta com data/hora
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    rep_dir = os.path.join("reports", ts); os.makedirs(rep_dir, exist_ok=True)
    curves = os.path.join(rep_dir, "curvas_treino.png")
    infer_csv = os.path.join(rep_dir, "inferencias_val.csv")
    report = os.path.join(rep_dir, "relatorio.md")
    _save_curves(history, curves)
    _write_inference_csv(infer_csv, va, origin, y, prob_v)

    os.makedirs(os.path.dirname(cfg.TRAIN_OUT) or ".", exist_ok=True)
    ckpt = {"state_dict": best_state, "model_name": "CNN2D",
            "n_chans": len(cfg.AI_CHANNELS), "n_classes": len(cfg.AI_LABELS),
            "input_window_samples": T, "norm_mu": mu, "norm_sd": sd}
    base = os.path.splitext(os.path.basename(cfg.TRAIN_OUT))[0]
    stamped = os.path.join(cfg.MODELS_DIR, f"{base}_{ts}.pt")
    torch.save(ckpt, stamped); torch.save(ckpt, cfg.TRAIN_OUT)   # datado + cópia canônica

    tr_acc_f, val_acc_f, tr_loss_f, val_loss_f = history[-1][2], history[-1][4], history[-1][1], history[-1][3]
    if tr_acc_f - val_acc_f > 0.15 and val_loss_f > tr_loss_f:
        fit = ("**Overfitting**: a acurácia de treino ficou bem acima da validação e o loss de validação é maior "
               "que o de treino. Ajuda: mais dados, mais augmentation ou menos épocas.")
    elif val_acc_f < 0.60:
        fit = ("Possível **underfitting**: a validação ficou baixa. Ajuda: treinar mais épocas, "
               "revisar a qualidade dos sinais ou a taxa de aprendizado.")
    else:
        fit = "Sem sinais fortes de over/underfitting: treino e validação caminham juntos ao longo das épocas."

    _write_report(report, {
        "ts_human": datetime.now().strftime("%d/%m/%Y %H:%M"), "acc_all": acc_all,
        "n_total": len(y), "n_tr": len(set(tr.tolist())), "n_val": len(va),
        "best_ep": best_ep, "epochs": cfg.TRAIN_EPOCHS, "comp": comp, "por_grupo": por_grupo,
        "fit_note": fit, "stamped": stamped, "canonical": cfg.TRAIN_OUT,
        "curves": curves, "infer_csv": infer_csv})

    print("-" * 64)
    print(f"Val unificada: {acc_all*100:.1f}% (melhor época {best_ep})")
    for n, q, a in por_grupo:
        print(f"  {n:16s}: {a*100:5.1f}%  ({q} val)")
    print(f"Modelo: {stamped}  (+ cópia {cfg.TRAIN_OUT})")
    print(f"Relatório: {report}\nCurvas: {curves}\nInferências: {infer_csv}")


# =====================================================================
# ============   IMAGENS-DICA (placeholders)   =======================
# =====================================================================
def cmd_images(_args):
    if not _CV2:
        sys.exit("cv2 não instalado: pip install opencv-python")
    os.makedirs(cfg.IMAGES_DIR, exist_ok=True)
    W, H, FONT = 1280, 720, cv2.FONT_HERSHEY_SIMPLEX

    def blank():
        return np.zeros((H, W, 3), dtype=np.uint8)

    def center(img, text, y, scale, color, thick):
        (tw, _), _ = cv2.getTextSize(text, FONT, scale, thick)
        cv2.putText(img, text, ((W - tw) // 2, y), FONT, scale, color, thick, cv2.LINE_AA)

    saved = []
    for meta in cfg.CLASSES.values():
        img = blank()
        cy = H // 2 - 40
        if meta.get("arrow") == "right":
            cv2.arrowedLine(img, (W // 2 - 240, cy), (W // 2 + 240, cy), (255, 255, 255), 24, tipLength=0.4)
            center(img, meta["cue"], H - 120, 2.2, (0, 255, 0), 5)
        elif meta.get("arrow") == "left":
            cv2.arrowedLine(img, (W // 2 + 240, cy), (W // 2 - 240, cy), (255, 255, 255), 24, tipLength=0.4)
            center(img, meta["cue"], H - 120, 2.2, (0, 255, 0), 5)
        else:
            center(img, meta["cue"], H // 2, 3.0, (0, 255, 0), 6)
            center(img, "relaxe, olhos abertos na tela", H // 2 + 90, 1.2, (0, 220, 255), 2)
        p = os.path.join(cfg.IMAGES_DIR, meta["image"]); cv2.imwrite(p, img); saved.append(p)

    img = blank()
    center(img, "BASELINE", H // 2 - 30, 3.0, (0, 255, 0), 6)
    center(img, "olhos abertos, relaxado, sem comando", H // 2 + 70, 1.2, (0, 220, 255), 2)
    p = os.path.join(cfg.IMAGES_DIR, cfg.BASELINE_IMAGE); cv2.imwrite(p, img); saved.append(p)

    img = blank()
    cv2.line(img, (W // 2 - 90, H // 2), (W // 2 + 90, H // 2), (255, 255, 255), 12)
    cv2.line(img, (W // 2, H // 2 - 90), (W // 2, H // 2 + 90), (255, 255, 255), 12)
    p = os.path.join(cfg.IMAGES_DIR, cfg.FIXATION_IMAGE); cv2.imwrite(p, img); saved.append(p)

    print("Imagens em", os.path.abspath(cfg.IMAGES_DIR))
    for s in saved:
        print("  ", os.path.basename(s))


# =====================================================================
# ============   CAPTURA (Cyton + BrainFlow)   =======================
# =====================================================================
class Display:
    """Janela em tela cheia (cv2) com imagens-dica. Sem cv2/USE_IMAGES => no-op."""

    def __init__(self):
        self.enabled = bool(cfg.USE_IMAGES and _CV2)
        self._ph = {}
        if cfg.USE_IMAGES and not _CV2:
            print("Aviso: USE_IMAGES=True mas cv2 ausente; dicas só em texto.")
        if not self.enabled:
            return
        cv2.namedWindow(cfg.WINDOW_NAME, cv2.WINDOW_NORMAL)
        if cfg.FULLSCREEN:
            cv2.setWindowProperty(cfg.WINDOW_NAME, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN)

    def _placeholder(self, text, arrow):
        key = (text, arrow)
        if key in self._ph:
            return self._ph[key].copy()
        h, w = 720, 1280
        img = np.zeros((h, w, 3), dtype=np.uint8)
        cx, cy = w // 2, h // 2
        if arrow == "right":
            cv2.arrowedLine(img, (cx - 220, cy), (cx + 220, cy), (255, 255, 255), 22, tipLength=0.4)
        elif arrow == "left":
            cv2.arrowedLine(img, (cx + 220, cy), (cx - 220, cy), (255, 255, 255), 22, tipLength=0.4)
        elif arrow == "cross":
            cv2.line(img, (cx - 70, cy), (cx + 70, cy), (255, 255, 255), 10)
            cv2.line(img, (cx, cy - 70), (cx, cy + 70), (255, 255, 255), 10)
        self._ph[key] = img
        return img.copy()

    def _frame(self, image_file, text, arrow):
        path = os.path.join(cfg.IMAGES_DIR, image_file) if image_file else None
        if path and os.path.exists(path):
            img = cv2.imread(path)
            if img is not None:
                return img
        return self._placeholder(text or "", arrow)

    def show(self, image_file, title=None, footer=None, arrow=None):
        if not self.enabled:
            return
        img = self._frame(image_file, title, arrow)
        if title:
            cv2.putText(img, title, (40, 90), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0, 255, 0), 4, cv2.LINE_AA)
        if footer:
            cv2.putText(img, footer, (40, img.shape[0] - 50), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 220, 255), 3, cv2.LINE_AA)
        cv2.imshow(cfg.WINDOW_NAME, img)
        cv2.waitKey(1)

    def pump(self):
        return -1 if not self.enabled else (cv2.waitKey(1) & 0xFF)

    def close(self):
        if self.enabled:
            cv2.destroyAllWindows()


def sleep_pump(display, seconds):
    t_end = time.time() + seconds
    while time.time() < t_end:
        if display is not None and display.pump() == 27:   # ESC
            raise KeyboardInterrupt
        time.sleep(0.03)


def cue_with_image(display, image_file, title, seconds, arrow=None):
    print(f"\n>>> {title}")
    for r in range(int(seconds), 0, -1):
        display.show(image_file, title, f"gravando em {r}s", arrow)
        print(f"    ...gravando em {r}s", end="\r", flush=True)
        sleep_pump(display, 1.0)
    display.show(image_file, title, "GRAVANDO", arrow)
    print("    >>> GRAVANDO AGORA           ")


def preprocess_capture(signal, sampling_rate):
    """Detrend linear (sempre) + notch/bandpass opcionais — para SALVAR a captura."""
    from brainflow.data_filter import DataFilter
    signal = np.ascontiguousarray(signal, dtype=np.float64)
    DataFilter.detrend(signal, cfg.DETREND_OPERATION)
    if cfg.APPLY_NOTCH:
        low = cfg.NOTCH_FREQ_HZ - cfg.NOTCH_WIDTH_HZ / 2.0
        high = cfg.NOTCH_FREQ_HZ + cfg.NOTCH_WIDTH_HZ / 2.0
        DataFilter.perform_bandstop(signal, sampling_rate, low, high,
                                    cfg.NOTCH_ORDER, cfg.NOTCH_TYPE, cfg.BANDPASS_RIPPLE)
    if cfg.APPLY_BANDPASS:
        DataFilter.perform_bandpass(signal, sampling_rate, cfg.BANDPASS_LOW_HZ, cfg.BANDPASS_HIGH_HZ,
                                    cfg.BANDPASS_ORDER, cfg.BANDPASS_TYPE, cfg.BANDPASS_RIPPLE)
    return signal


def build_trial_sequence():
    trials = []
    for name in cfg.CLASSES:
        trials.extend([name] * cfg.REPETITIONS_PER_CLASS)
    random.shuffle(trials)
    return trials


def configure_sampling_rate(board, BoardShim):
    default_sr = BoardShim.get_sampling_rate(cfg.BOARD_ID)
    target = cfg.SAMPLING_RATE or default_sr
    if target == default_sr:
        return target
    cmd = cfg.CYTON_SAMPLE_RATE_CMDS.get(target)
    if cmd is None:
        print(f"Aviso: taxa {target} Hz não suportada; usando {default_sr} Hz.")
        return default_sr
    try:
        resp = board.config_board(cmd)
        print(f"Taxa configurada: {target} Hz (cmd '{cmd}'). Resposta: {resp!r}")
        print("  Obs.: trocar a taxa na Cyton exige WiFi Shield; no dongle USB fica 250 Hz.")
    except Exception as e:
        print(f"Aviso: não troquei a taxa ({e}); uso {target} Hz só no cálculo.")
    return target


def record_window(board, n_samples, display=None, poll=0.05):
    board.get_board_data()
    buffer = None
    while True:
        time.sleep(poll)
        if display is not None and display.pump() == 27:
            raise KeyboardInterrupt
        chunk = board.get_board_data()
        if chunk.shape[1] == 0:
            continue
        buffer = chunk if buffer is None else np.concatenate([buffer, chunk], axis=1)
        if buffer.shape[1] >= n_samples:
            return buffer[:, :n_samples]


def save_window(path, processed, n_samples, code, ts_data):
    names = list(cfg.CHANNEL_MAP.keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sample_index", "timestamp_brainflow", "label"] + [f"{n}_uV" for n in names])
        for i in range(n_samples):
            w.writerow([i, ts_data[i] if ts_data is not None else "", code]
                       + [f"{processed[n][i]:.1f}" for n in names])


def cmd_capture(_args):
    from brainflow.board_shim import BoardShim, BrainFlowInputParams

    if cfg.RANDOM_SEED is not None:
        random.seed(cfg.RANDOM_SEED)

    BoardShim.enable_dev_board_logger()
    params = BrainFlowInputParams()
    params.serial_port = cfg.SERIAL_PORT
    board = BoardShim(cfg.BOARD_ID, params)

    eeg_channels = BoardShim.get_eeg_channels(cfg.BOARD_ID)
    try:
        ts_channel = BoardShim.get_timestamp_channel(cfg.BOARD_ID)
    except Exception:
        ts_channel = None

    board.prepare_session()
    sampling_rate = configure_sampling_rate(board, BoardShim)
    window_samples = int(cfg.WINDOW_SECONDS * sampling_rate)
    n_per_run = cfg.REPETITIONS_PER_CLASS * len(cfg.CLASSES)

    print("=" * 60)
    print(f"Taxa ........: {sampling_rate} Hz | janela {cfg.WINDOW_SECONDS}s = {window_samples} amostras")
    print(f"Canais ......: {cfg.CHANNEL_MAP} (EEG BrainFlow {eeg_channels})")
    print(f"Classes .....: {list(cfg.CLASSES)} | {n_per_run} trials/run | {cfg.NUM_RUNS} run(s)")
    print(f"Imagens .....: {cfg.USE_IMAGES} (pasta '{cfg.IMAGES_DIR}')")
    print("=" * 60)

    display = Display()
    board.start_stream()
    print(f"Stream iniciado. Estabilizando {cfg.STABILIZE_SECONDS}s...")
    time.sleep(cfg.STABILIZE_SECONDS)

    try:
        for run in range(cfg.NUM_RUNS):
            run_id = f"R{int(cfg.RUN_ID.lstrip('Rr') or 1) + run}"
            run_dir = os.path.join(cfg.OUTPUT_DIR, f"{cfg.SUBJECT_ID}_{run_id}")
            os.makedirs(run_dir, exist_ok=True)
            labels_path = os.path.join(run_dir, f"{cfg.SUBJECT_ID}{run_id}_labels.csv")
            lf = open(labels_path, "w", newline="", encoding="utf-8")
            lw = csv.writer(lf)
            lw.writerow(["trial_index", "class", "code", "start_iso", "file"])
            print(f"\n########## RUN {run + 1}/{cfg.NUM_RUNS} ({run_id}) ##########")

            if cfg.BASELINE_SECONDS > 0:
                cue_with_image(display, cfg.BASELINE_IMAGE, "BASELINE: olhos abertos, relaxado",
                               cfg.CUE_SECONDS, arrow="cross")
                data = record_window(board, int(cfg.BASELINE_SECONDS * sampling_rate), display)
                processed = {n: preprocess_capture(data[eeg_channels[idx], :], sampling_rate)
                             for n, idx in cfg.CHANNEL_MAP.items()}
                ts = data[ts_channel, :] if ts_channel is not None else None
                save_window(os.path.join(run_dir, f"{cfg.SUBJECT_ID}{run_id}_BEO.csv"),
                            processed, int(cfg.BASELINE_SECONDS * sampling_rate), "BEO", ts)

            for trial_idx, name in enumerate(build_trial_sequence(), start=1):
                meta = cfg.CLASSES[name]
                start_iso = datetime.now().isoformat(timespec="milliseconds")
                cue_with_image(display, meta["image"], f"[{trial_idx}/{n_per_run}] {meta['cue']}",
                               cfg.CUE_SECONDS, arrow=meta.get("arrow"))
                data = record_window(board, window_samples, display)
                processed = {n: preprocess_capture(data[eeg_channels[idx], :], sampling_rate)
                             for n, idx in cfg.CHANNEL_MAP.items()}
                ts = data[ts_channel, :] if ts_channel is not None else None
                fname = f"{cfg.SUBJECT_ID}{run_id}_{meta['code']}_{trial_idx:03d}.csv"
                save_window(os.path.join(run_dir, fname), processed, window_samples, meta["code"], ts)
                lw.writerow([trial_idx, name, meta["code"], start_iso, fname]); lf.flush()
                print(f"    salvo: {fname}")
                if cfg.INTER_TRIAL_SECONDS > 0:
                    display.show(cfg.FIXATION_IMAGE, footer="+", arrow="cross")
                    sleep_pump(display, cfg.INTER_TRIAL_SECONDS)
            lf.close()
            print(f"Labels: {labels_path}")
    except KeyboardInterrupt:
        print("\nInterrompido pelo usuário.")
    finally:
        display.close()
        board.stop_stream()
        board.release_session()
        print("\nSessão encerrada. Dados em:", os.path.abspath(cfg.OUTPUT_DIR))


# =====================================================================
# ============   CLI   ================================================
# =====================================================================
def main():
    ap = argparse.ArgumentParser(description="BCI Motor Imagery — captura e classificação")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("capture", help="grava janelas de 4 s da Cyton")
    sub.add_parser("images", help="(re)gera as imagens-dica")
    sub.add_parser("train", help="treina a CNN2D (EDF do EEGBCI + seus CSVs)")

    pc = sub.add_parser("classify", help="classifica CSV capturados ou EDF antigos")
    pc.add_argument("paths", nargs="*", help="arquivos/pastas (vazio = recordings/)")
    pc.add_argument("--edf", action="store_true", help="classifica os EDF antigos (EEGBCI)")

    args = ap.parse_args()
    {"capture": cmd_capture, "images": cmd_images,
     "train": cmd_train, "classify": cmd_classify}[args.cmd](args)


if __name__ == "__main__":
    main()
