"""Tabla 5.5 de la tesis (ordenamiento por niveles y las tres familias de estimadores).

Modo por defecto (idéntico a la Tabla 5.5 y Figura 5.2 de la tesis):
  - Las 6 intervenciones principales con WLS y niveles del ordenamiento principal (B4 ``sin_agua_inodoro``,
    Holm sobre m = 15 comparaciones);
  - Agua por red e inodoro con descarga desde B4 ``con_8_armonizadas`` (sensibilidad B7);
  - Multi-Head TARNet (media, DE e IC 95 % entre 10 semillas, B12);
  - CEVAE de Pyro (media, DE e IC 95 % entre 10 semillas, B13).
Con ``--con-8-armonizadas`` usa las 8 filas exclusivamente de ``con_8_armonizadas``.
Con ``--sin-agua-inodoro`` exporta únicamente las 6 intervenciones principales.
"""
import sys

import pandas as pd

from _base import csv, guardar

red = csv("B12", "tarnet_10_semillas_resumen_B12.csv")
red = red[red.configuracion == "final_B21"].set_index("intervencion")
cev = csv("B13", "cevae_pyro_resumen_B13.csv").set_index("intervencion")

if "--con-8-armonizadas" in sys.argv:
    niv = csv("B4", "efectos_y_niveles_con_8_armonizadas_B4.csv").set_index("intervencion")
    niv["fuente_wls"] = "con_8_armonizadas"
elif "--sin-agua-inodoro" in sys.argv:
    niv = csv("B4", "efectos_y_niveles_sin_agua_inodoro_B4.csv").set_index("intervencion")
    niv["fuente_wls"] = "sin_agua_inodoro"
else:
    n6 = csv("B4", "efectos_y_niveles_sin_agua_inodoro_B4.csv").set_index("intervencion")
    n6["fuente_wls"] = "principal_6"
    n8 = csv("B4", "efectos_y_niveles_con_8_armonizadas_B4.csv").set_index("intervencion")
    n2 = n8.loc[["water_piped", "toilet_flush"]].copy()
    n2["fuente_wls"] = "armonizada_B7"
    niv = pd.concat([n6, n2])

t = niv[["etiqueta", "fuente_wls", "vidas_puntual", "ic95_boot_inf", "ic95_boot_sup", "nivel_ic95", "nivel_holm"]].copy()
t = t.rename(columns={"vidas_puntual": "vidas"})
t["tarnet_media"], t["tarnet_de"] = red["media"], red["de"]
t["tarnet_ic_inf"], t["tarnet_ic_sup"] = red["ic95_inf"], red["ic95_sup"]
t["cevae_media"], t["cevae_de"] = cev["pyro_media"], cev["pyro_de"]
t["cevae_ic_inf"], t["cevae_ic_sup"] = cev["pyro_ic95_inf"], cev["pyro_ic95_sup"]
guardar(t.reset_index().sort_values("vidas", ascending=False), "tabla_5_4")
