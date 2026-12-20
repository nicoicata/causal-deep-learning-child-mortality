"""B8-B11: verificación de cada cambio de Multi-Head TARNet con UNA corrida (semilla original 42).

Uso: .venv/Scripts/python.exe scripts/bloque_b/b8_b11_red.py B8   (o B9, B10, B11)

Para la corrección indicada entrena con la semilla 42:
- «original»: todas las opciones apagadas (control: debe reproducir la corrida vigente);
- «acumulada»: las opciones de B8 hasta la corrección indicada (estado del código en ese commit);
- «aislada»: solo la opción de la corrección indicada.
Las cifras son de dirección; las definitivas salen de B12 (10 semillas).
Los pesos se guardan en datasets/processed/bloque_b/ (ignorado); aquí solo se escriben agregados.
"""
import sys

import pandas as pd

from comun import Cronometro, guardar_json
from src.bloque_b import dir_artefactos, dir_resultados
from src.bloque_b.datos import cargar_megacohorte_extendida
from src.bloque_b.tarnet import TRATAMIENTOS_RED, OpcionesRed, entrenar

CORR = sys.argv[1]
ORDEN = ["B8", "B9", "B10", "B11"]
OPCION = {"B8": {"pais": True}, "B9": {"mascara_primogenitos": True},
          "B10": {"particion": "conglomerado"}, "B11": {"indicadores_faltantes": True}}

acum = {}
for c in ORDEN[: ORDEN.index(CORR) + 1]:
    acum.update(OPCION[c])
configs = {"original": OpcionesRed(), "acumulada": OpcionesRed(**acum), "aislada": OpcionesRed(**OPCION[CORR])}

reloj = Cronometro()
OUT = dir_resultados(CORR)
df = cargar_megacohorte_extendida()
res, filas = {}, []
for nombre, op in configs.items():
    r = entrenar(df, op, semilla=42, ruta_pesos=dir_artefactos() / f"tarnet_{CORR}_{nombre}_seed42_v2.pt")
    res[nombre] = {k: v for k, v in r.items() if not k.startswith("_")}
    for t in TRATAMIENTOS_RED:
        filas.append({"configuracion": nombre, "opciones": op.etiqueta(), "intervencion": t,
                      "cde_vidas": r["efectos"][t]["cde_vidas"], "aislado_vidas": r["efectos"][t]["aislado_vidas"],
                      "mejor_epoca": r["mejor_epoca"], "auc_val": r["auc_val"], "perdida_val": r["mejor_perdida_val"],
                      "n_covariables": r["n_covariables"], "conglomerados_compartidos": r["conglomerados_compartidos"]})
    print(f"{nombre:10s} {op.etiqueta():35s} época {r['mejor_epoca']:2d} pérdida {r['mejor_perdida_val']:.5f} "
          f"AUC {r['auc_val']:.4f} p={r['n_covariables']} compartidos={r['conglomerados_compartidos']}")

tabla = pd.DataFrame(filas)
ancha = tabla.pivot(index="intervencion", columns="configuracion", values="cde_vidas").reindex(TRATAMIENTOS_RED)
ancha["delta_acumulada"] = ancha["acumulada"] - ancha["original"]
ancha["delta_aislada"] = ancha["aislada"] - ancha["original"]
tabla.to_csv(OUT / f"red_una_corrida_{CORR}.csv", index=False, float_format="%.4f")
ancha.to_csv(OUT / f"red_cde_comparacion_{CORR}.csv", float_format="%.4f")
guardar_json({"correccion": CORR, "corridas": res, "tiempo_s": reloj()}, OUT / f"{CORR}_resumen.json")
print(ancha.round(2).to_string())
print("tiempo_s", reloj())
