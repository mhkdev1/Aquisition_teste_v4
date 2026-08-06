# -*- coding: utf-8 -*-
"""
plot_channels.py
================
Plota APENAS os canais de um CSV gravado pelo `bci.py capture`.

Detecta automaticamente as colunas de canal (terminadas em "_uV" ou
"_uV_detrend"), então funciona com qualquer montagem do CHANNEL_MAP.

Uso:
    python plot_channels.py                      # CSV mais recente em recordings/
    python plot_channels.py caminho/arquivo.csv  # plota um trial especifico
"""

import csv
import sys
import glob
import os
from pathlib import Path

import matplotlib.pyplot as plt

import config as cfg


def _latest_csv():
    """CSV mais recente em OUTPUT_DIR (ignora os logs de rótulos)."""
    files = [f for f in glob.glob(os.path.join(cfg.OUTPUT_DIR, "**", "*.csv"), recursive=True)
             if "_labels" not in os.path.basename(f)]
    if not files:
        sys.exit(f"Nenhum CSV em {cfg.OUTPUT_DIR}/. Passe o caminho: python plot_channels.py <arquivo.csv>")
    return max(files, key=os.path.getmtime)


def load_channels(csv_path: str):
    """Retorna (x, {nome_canal: [valores]}) lendo só as colunas de canal."""
    csv_path = Path(csv_path)
    with csv_path.open("r", encoding="utf-8", newline="") as file:
        rows = list(csv.DictReader(file))
    if not rows:
        raise ValueError(f"O arquivo {csv_path} está vazio.")

    # Colunas de canal = terminam em _uV (novo) ou _uV_detrend (antigo)
    chan_cols = [c for c in rows[0]
                 if c.endswith("_uV") or c.endswith("_uV_detrend")]
    if not chan_cols:
        raise ValueError(f"Nenhuma coluna de canal encontrada em {csv_path}.")

    channels = {
        col.replace("_uV_detrend", "").replace("_uV", ""): [float(r[col]) for r in rows]
        for col in chan_cols
    }
    # eixo x: sample_index se existir, senão índice da linha
    if "sample_index" in rows[0]:
        x = [int(r["sample_index"]) for r in rows]
    else:
        x = list(range(len(rows)))
    return x, channels


def plot_channels(csv_path: str, output_path: str | None = None):
    x, channels = load_channels(csv_path)

    fig, ax = plt.subplots(figsize=(12, 5))
    for name, values in channels.items():
        ax.plot(x, values, label=name, linewidth=1.2)

    ax.set_title(f"Sinais EEG - {Path(csv_path).name}")
    ax.set_xlabel("Índice da amostra")
    ax.set_ylabel("Amplitude (uV)")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()

    if output_path is None:
        output_path = str(Path(csv_path).with_suffix(".png"))
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    print(f"Gráfico salvo em: {output_path}")


if __name__ == "__main__":
    csv_file = sys.argv[1] if len(sys.argv) > 1 else _latest_csv()
    plot_channels(csv_file)
