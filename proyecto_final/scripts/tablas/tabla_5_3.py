"""Tabla 5.4 de la tesis (cobertura ponderada y soporte común de las intervenciones, B19).

Lee ``resultados_bloque_B/B19/cobertura_soporte_comun_B19.csv``, que incluye las 8 intervenciones en su
codificación original más las 2 filas armonizadas de agua e inodoro (B7), con ``max_iter = 5000``.
"""
from _base import csv, guardar

t = csv("B19", "cobertura_soporte_comun_B19.csv")
guardar(t, "tabla_5_4_cobertura_soporte")
