"""Figura 5.4 (PDF p. 94): valores E puntuales y del IC por intervención (B3)."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from _base import SALIDA, csv

r = csv("B3", "refutacion_evalores_B3.csv").sort_values("e_valor")
fig, ax = plt.subplots(figsize=(8, 5))
ax.barh(r["etiqueta"], r["e_valor"], color="#2e86c1", label="Valor E puntual")
ax.barh(r["etiqueta"], r["e_valor_ic"], color="#1f4e79", label="Valor E del IC")
ax.axvline(2, ls="--", color="gray")
ax.legend()
ax.set_xlabel("Valor E")
fig.tight_layout()
SALIDA.mkdir(exist_ok=True)
fig.savefig(SALIDA / "figura_5_4.png", dpi=200)
print(f"-> {SALIDA / 'figura_5_4.png'}")
