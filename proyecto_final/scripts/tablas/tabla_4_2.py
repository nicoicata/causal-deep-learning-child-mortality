"""Tabla 4.2 (PDF p. 73): CATE ponderados por estratos en Bolivia (TARNet y Dragonnet de educación).

Por defecto: media ± DE, rango e IC entre las 10 semillas de B12 (B18), en vidas salvadas por 1.000, con la
diferencia emparejada Dragonnet − TARNet. ``--once`` incluye además la semilla original del cuaderno (11 corridas).
``--cuaderno`` ejecuta el cuaderno 03 vigente (una sola semilla, 21092026) en una copia temporal del proyecto.
"""
import sys

from _base import csv, cuaderno, guardar

if "--cuaderno" in sys.argv:
    cuaderno("03_causal_deep_learning_tarnet_dragonnet", "Tabla 4.2 vigente (PDF p. 73), una sola semilla.")
else:
    nombre = "cate_bolivia_11_semillas_con_original_B18.csv" if "--once" in sys.argv else "cate_bolivia_10_semillas_B18.csv"
    guardar(csv("B18", nombre), "tabla_4_2")
