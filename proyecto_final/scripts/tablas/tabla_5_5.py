"""Tabla 5.5 (PDF p. 92): heterogeneidad por país del efecto WLS (B17).

Mismos países e intervenciones que la tabla vigente (parto, espaciamiento y educación en 6 países).
Columnas «vigente» (fórmula del cuaderno 07, reproducida) y «victora» (especificación de B3 dentro del país,
con la educación del ajuste de B2). Errores agrupados por país_v001.
"""
from _base import csv, guardar

t = csv("B17", "heterogeneidad_pais_B17.csv")
cols = ["pais", "intervencion", "etiqueta", "vigente_n", "vigente_vidas", "vigente_ic_inf", "vigente_ic_sup",
        "victora_n", "victora_vidas", "victora_ee", "victora_ic_inf", "victora_ic_sup", "victora_p", "diferencia_vidas",
        "nota"]
guardar(t[[c for c in cols if c in t.columns]], "tabla_5_5")
