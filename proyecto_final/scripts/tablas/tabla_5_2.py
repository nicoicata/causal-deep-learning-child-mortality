"""Tabla 5.2 (PDF p. 82): especificación de dominio, conjuntos de ajuste, poblaciones y efectos WLS.

Especificación principal desde el Bloque B: ajuste="victora" (B3). ``--original`` reproduce la vigente.
"""
import sys

from _base import csv, guardar

c = csv("B3", "comparacion_original_victora_B3.csv")
v = csv("B3", "efectos_victora_B3.csv").set_index("intervencion")
if "--original" in sys.argv:
    t = c[["etiqueta", "original_n", "original_vidas", "original_ee", "original_ic"]]
else:
    t = c[["intervencion", "etiqueta", "victora_poblacion", "victora_n", "victora_vidas", "victora_ee",
           "victora_ic", "victora_p"]].copy()
    t["n_conglomerados"] = t["intervencion"].map(v["n_conglomerados"])
guardar(t, "tabla_5_2" + ("_original" if "--original" in sys.argv else ""))
