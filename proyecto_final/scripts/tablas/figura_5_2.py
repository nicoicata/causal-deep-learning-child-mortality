"""Figura 5.2 de la tesis: efectos WLS por nivel con IC 95 % bootstrap (desde tabla_5_4)."""
import subprocess
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from _base import SALIDA

ruta = SALIDA / "tabla_5_4.csv"
subprocess.run([sys.executable, str(Path(__file__).with_name("tabla_5_4.py"))], check=True)
t = pd.read_csv(ruta).sort_values("vidas")
colores = {1: "#1f4e79", 2: "#2e86c1", 3: "#aab7b8", 4: "#d5d8dc"}
fig, ax = plt.subplots(figsize=(9, 5))
etiquetas = t["etiqueta"] if "etiqueta" in t.columns else t["intervencion"]
ax.barh(etiquetas, t["vidas"], xerr=[t["vidas"] - t["ic95_boot_inf"], t["ic95_boot_sup"] - t["vidas"]],
        color=[colores.get(n, "#999999") for n in t["nivel_ic95"]], capsize=3)
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Vidas salvadas por 1.000 nacidos vivos (WLS, IC 95 % bootstrap conjunto)")
fig.tight_layout()
SALIDA.mkdir(exist_ok=True)
fig.savefig(SALIDA / "figura_5_2.png", dpi=200)
print(f"-> {SALIDA / 'figura_5_2.png'}")
