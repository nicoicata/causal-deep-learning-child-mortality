"""Tabla nueva (sección de calibración): banco semisintético con efecto conocido (−20 por 1.000), 4 escenarios.

WLS y TARNet de un cabezal: réplicas de B14 (escenarios 1-3) y de su ajuste (escenario 4).
CEVAE de Pyro: actualización de B14 por el ajuste de B13. El CEVAE propio se muestra como histórico (descartado).
"""
from _base import csv, guardar

ORDEN = {"sin_confusion": 1, "confusion_observada": 2, "confusion_no_observada": 3, "no_lineal": 4}
t = csv("B14", "semisintetico_resumen_4_escenarios_B14.csv")
t["n_escenario"] = t["escenario"].map(ORDEN)
guardar(t.sort_values(["n_escenario", "estimador"]).drop(columns="n_escenario"), "tabla_banco_semisintetico")
