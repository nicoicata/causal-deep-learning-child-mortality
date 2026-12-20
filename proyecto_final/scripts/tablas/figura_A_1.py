"""Figura A.1 (Anexo A): estabilidad submuestral (50 submuestras del 80 %) de las intervenciones, B3."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _base import SALIDA, csv

r = csv("B3", "refutacion_evalores_B3.csv")
y = list(range(len(r)))
fig, ax = plt.subplots(figsize=(8, 5))
ax.plot(-r["vidas_por_1000"], y, "o", label="Muestra completa (coeficiente ‰)")
ax.hlines(y, r["submuestreo_p2_5"], r["submuestreo_p97_5"], label="Percentiles 2,5–97,5 de las submuestras")
ax.set_yticks(y)
ax.set_yticklabels(r["etiqueta"])
ax.axvline(0, color="black", lw=0.8)
ax.set_xlabel("Coeficiente crudo (‰; negativo = protector)")
ax.legend(fontsize=8)
fig.tight_layout()
SALIDA.mkdir(exist_ok=True)
fig.savefig(SALIDA / "figura_A_1.png", dpi=200)
print(f"-> {SALIDA / 'figura_A_1.png'}")
