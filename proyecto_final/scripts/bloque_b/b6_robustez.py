"""B6 (observación menor): valores de robustez frente a una covariable observada de referencia.

Sobre la especificación de B3: cotas de Cinelli y Hazlett (2020) para un confusor no observado 1, 2 y 3
veces tan fuerte como la covariable de referencia, para explicar el tratamiento y el desenlace.

Referencia (prompt): el índice de bienes; si no está en el conjunto, la educación de la pareja.
En educación y alfabetización ninguna de las dos está (son mediadores excluidos en B2/B3):
- alfabetización -> educación materna (confusor previo incluido, el más fuerte disponible);
- educación -> residencia en la infancia «campo» (v103 = 3), el único indicador socioeconómico
  de origen en su conjunto.
"""
import pandas as pd

from comun import Cronometro, guardar_json
from src.bloque_b import dir_resultados
from src.bloque_b.datos import cargar_megacohorte_extendida
from src.bloque_b.especificaciones import ETIQUETAS, TRATAMIENTOS
from src.bloque_b.refutacion import benchmark_cinelli_hazlett
from src.bloque_b.wls import estimar

reloj = Cronometro()
OUT = dir_resultados("B6")
df = cargar_megacohorte_extendida()

filas = []
for t in TRATAMIENTOS:
    r = estimar(df, t, "victora")
    esp = r["_esp"]
    if "household_assets_score" in esp.controles:
        ref = "household_assets_score"
    elif "partner_edu_secondary_v2" in esp.controles:
        ref = "partner_edu_secondary_v2"
    elif "treatment_maternal_edu" in esp.controles:
        ref = "treatment_maternal_edu"
    else:
        ref = "C(childhood_residence)[T.3.0]"
    for f in benchmark_cinelli_hazlett(r["_sub"], esp, ref):
        filas.append({"intervencion": t, "etiqueta": ETIQUETAS[t], "rv_agrupado_pct_B3": None, **f})
    print(t, ref, [(f["k"], round(f.get("vidas_ajustadas", float("nan")), 2), f.get("anula_significancia")) for f in filas[-3:]])

tabla = pd.DataFrame(filas)
b3 = pd.read_csv(dir_resultados("B3") / "refutacion_evalores_B3.csv").set_index("intervencion")
tabla["rv_agrupado_pct_B3"] = tabla["intervencion"].map(b3["rv_pct"])
tabla["rv_alfa_agrupado_pct_B3"] = tabla["intervencion"].map(b3["rv_alfa_pct"])
tabla.to_csv(OUT / "robustez_benchmark_B6.csv", index=False, float_format="%.4f")
guardar_json({"filas": tabla.to_dict("records"), "tiempo_s": reloj()}, OUT / "B6_resumen.json")
print(tabla[["intervencion", "referencia", "k", "r2_d_xj_pct", "r2_y_xj_pct", "rv_clasico_pct", "r2_d_z_pct",
             "r2_y_z_pct", "vidas", "vidas_ajustadas", "ic95_vidas_inf", "ic95_vidas_sup", "anula_significancia"]]
      .round(3).to_string(index=False))
print("tiempo_s", reloj())
