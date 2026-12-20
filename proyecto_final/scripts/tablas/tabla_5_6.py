"""Tabla 5.8 de la tesis: RR ajustados, valores E y RV (B3), con cota frente a covariable de referencia
(B6, k = 1 y k que anula la significancia) y agua e inodoro armonizados (B7)."""
from _base import csv, guardar

r = csv("B3", "refutacion_evalores_B3.csv").set_index("intervencion")
b6_all = csv("B6", "robustez_benchmark_B6.csv")
b6 = b6_all[b6_all.k == 1].set_index("intervencion")
b7 = csv("B7", "refutacion_evalores_agua_inodoro_B7.csv").set_index("intervencion")
cols = ["rr", "rr_ic_inf", "rr_ic_sup", "e_valor", "e_valor_ic", "rv_pct", "rv_alfa_pct"]
t = r[["etiqueta", "vidas_por_1000"] + cols].copy()
for c in cols:
    t.loc[b7.index, c + "_armonizado_B7"] = b7[c]
t["referencia_B6"] = b6["referencia"]
t["vidas_con_confusor_1x_referencia"] = b6["vidas_ajustadas"]
k_anula = {}
for interv, g in b6_all.groupby("intervencion"):
    an = g[g["anula_significancia"]]["k"]
    k_anula[interv] = f"k={int(an.min())}" if len(an) else ">3"
t["k_anula_significancia"] = t.index.map(k_anula)
guardar(t.reset_index(), "tabla_5_6")
