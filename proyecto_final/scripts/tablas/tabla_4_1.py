"""Tabla 4.1 (tesis p. 53): consolidación de estimadores clásicos y neuronales en Bolivia.

Por defecto exporta el resumen neuronal de 10 semillas unificado desde B18 (``cate_bolivia_10_semillas_B18.csv``,
fila ``Total (ATE)``: TARNet y Dragonnet con ``weight_decay = 5e-4``, ``ReduceLROnPlateau`` y las 10 semillas
de B12), garantizando coherencia exacta con la Tabla 4.2.
Con ``--cuaderno`` ejecuta además el cuaderno 02/03 en una copia temporal para reproducir las filas clásicas.
"""
import sys

import pandas as pd

from _base import csv, cuaderno, guardar

if "--cuaderno" in sys.argv:
    cuaderno("02_causal_dag_and_classical_benchmarks", "Tabla 4.1 (filas clásicas, Bolivia): cuaderno 02.")
    cuaderno("03_causal_deep_learning_tarnet_dragonnet", "Tabla 4.1 (corrida diagnóstica 1 semilla): cuaderno 03.")
else:
    b18 = csv("B18", "cate_bolivia_10_semillas_B18.csv")
    tot = b18[b18["estrato"] == "Total (ATE)"].iloc[0]
    res = pd.DataFrame([
        {"modelo": "TARNet (10 semillas, B18)", "n_val_medio": tot["n_medio"],
         "ate_vidas_media": tot["tarnet_media"], "de_semillas": tot["tarnet_de"],
         "ic95_inf": tot["tarnet_ic95_inf"], "ic95_sup": tot["tarnet_ic95_sup"],
         "min": tot["tarnet_min"], "max": tot["tarnet_max"]},
        {"modelo": "Dragonnet (10 semillas, B18)", "n_val_medio": tot["n_medio"],
         "ate_vidas_media": tot["dragonnet_media"], "de_semillas": tot["dragonnet_de"],
         "ic95_inf": tot["dragonnet_ic95_inf"], "ic95_sup": tot["dragonnet_ic95_sup"],
         "min": tot["dragonnet_min"], "max": tot["dragonnet_max"]},
    ])
    guardar(res, "tabla_4_1_neural_b18")
