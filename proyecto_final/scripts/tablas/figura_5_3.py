"""Figura 5.3 (PDF p. 93): heterogeneidad por país, especificación anterior frente a conjuntos de ajuste por intervención (desde tabla_5_5, B17)."""
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from _base import SALIDA

ruta = SALIDA / "tabla_5_5.csv"
if not ruta.exists():
    subprocess.run([sys.executable, str(Path(__file__).with_name("tabla_5_5.py"))], check=True)
t = pd.read_csv(ruta).dropna(subset=["victora_vidas"])
# Dos paneles arriba y uno abajo; el hueco de abajo a la derecha lleva la leyenda.
fig, axs = plt.subplots(2, 2, figsize=(10, 8.6), sharex=True)
paneles = [axs[0, 0], axs[0, 1], axs[1, 0]]
for ax, i in zip(paneles, t["etiqueta"].unique()):
    g = t[t.etiqueta == i].reset_index(drop=True)
    y = np.arange(len(g))
    ax.errorbar(g["vigente_vidas"], y + 0.15, xerr=[g["vigente_vidas"] - g["vigente_ic_inf"],
                g["vigente_ic_sup"] - g["vigente_vidas"]], fmt="o", color="#aab7b8", capsize=3,
                markersize=7, label="Especificación anterior")
    ax.errorbar(g["victora_vidas"], y - 0.15, xerr=[g["victora_vidas"] - g["victora_ic_inf"],
                g["victora_ic_sup"] - g["victora_vidas"]], fmt="o", color="#1f4e79", capsize=3,
                markersize=7, label="Conjuntos de ajuste por intervención")
    ax.set_yticks(y, g["pais"])
    ax.tick_params(axis="both", labelsize=14, labelbottom=True)
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(i, fontsize=16)
    ax.set_xlabel("Vidas salvadas por 1.000 nacidos vivos", fontsize=13)
hueco = axs[1, 1]
hueco.axis("off")
handles, labels = paneles[0].get_legend_handles_labels()
hueco.legend(handles, labels, loc="center", fontsize=14, frameon=False,
             title="IC 95 %, errores por país_v001", title_fontsize=13)
fig.tight_layout()
SALIDA.mkdir(exist_ok=True)
fig.savefig(SALIDA / "figura_5_3.png", dpi=200)
print(f"-> {SALIDA / 'figura_5_3.png'}")
