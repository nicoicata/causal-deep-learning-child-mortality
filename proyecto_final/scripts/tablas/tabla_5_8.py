"""Tabla 5.11 de la tesis: insumos del veredicto por criterio de las tres familias (Bolivia y región).

Reúne lo que cada criterio necesita de cada familia: Bolivia (B18), C2 (B12), C3 (B3 frente a B12 y B13),
C4 (B3 para el WLS; B12 para la red), C5 (B5, B12, B13 y B18) y C6 (B3, B6).
"""
import pandas as pd

from _base import csv, guardar

b3 = csv("B3", "refutacion_evalores_B3.csv").set_index("intervencion")
c2 = csv("B12", "criterio_C2_por_semilla_B12.csv")
c3 = csv("B12", "criterio_C3_wls_corregido_B12.csv")
c3 = c3[c3.configuracion == "final_B21"].set_index("intervencion")
red = csv("B12", "tarnet_10_semillas_resumen_B12.csv")
red = red[red.configuracion == "final_B21"].set_index("intervencion")
c4 = csv("B12", "criterio_C4_red_resumen_B12.csv")
cev = csv("B13", "cevae_pyro_resumen_B13.csv").set_index("intervencion")
b5 = csv("B5", "un_hijo_por_madre_B5.csv").set_index("intervencion")
b18 = csv("B18", "cate_bolivia_10_semillas_B18.csv")
bol = b18[b18["estrato"] == "Total (ATE)"].iloc[0]
filas = []
for t in b3.index:
    filas.append({"intervencion": t, "wls_vidas": b3.loc[t, "vidas_por_1000"], "wls_placebo_p": b3.loc[t, "placebo_p"],
                  "wls_neg_p": b3.loc[t, "neg_p"], "wls_cv_submuestra": b3.loc[t, "submuestreo_cv_pct"],
                  "wls_e": b3.loc[t, "e_valor"], "wls_rv": b3.loc[t, "rv_pct"], "wls_un_hijo": b5.loc[t, "B5_vidas"],
                  "red_media": red.loc[t, "media"], "red_de_semillas": red.loc[t, "de"],
                  "red_wls_en_rango": bool(c3.loc[t, "wls_corregido_en_rango"]),
                  "red_placebo_media": c4[(c4.prueba == "placebo") & (c4.intervencion == t)]["mean"].iloc[0],
                  "cevae_media": cev.loc[t, "pyro_media"], "cevae_de_semillas": cev.loc[t, "pyro_de"],
                  "cevae_signo_estable": cev.loc[t, "pyro_signo_estable"]})
fin = c2[c2.configuracion == "final_B21"]
print("Bolivia B18 (10 semillas): TARNet", round(bol.tarnet_media, 2), "±", round(bol.tarnet_de, 2),
      "| Dragonnet", round(bol.dragonnet_media, 2), "±", round(bol.dragonnet_de, 2))
print("C2 red (media de 10 semillas, pob común): basal", round(fin.basal_permil.mean(), 2), "| suma de aislados",
      round(fin.suma_aislados_vidas.mean(), 2), "| efecto conjunto", round(fin.efecto_conjunto_vidas.mean(), 2))
guardar(pd.DataFrame(filas), "tabla_5_8_insumos")
