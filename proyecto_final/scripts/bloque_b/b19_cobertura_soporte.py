"""B19 (Tabla 5.3): cobertura ponderada y soporte común con las muestras y los conjuntos de ajuste de B3.

Pedido en el Bloque D (D0): la Tabla 5.3 vigente se calculó sobre la partición de entrenamiento de la red
y con el puntaje de propensión de sus 23 covariables. Aquí se recalcula con la población y el conjunto de
ajuste de cada intervención (B3, con la educación del ajuste de B2), igual que ``scripts/tablas/tabla_5_3.py``
(B16), y se agregan agua e inodoro armonizados (B7).

- Cobertura: media del tratamiento ponderada con ``sample_weight`` en la población analizada.
- Soporte común: proporción de la población cuyo puntaje de propensión (regresión logística sobre el
  conjunto de ajuste) cae dentro del rango compartido por tratados y no tratados.
"""
import numpy as np
import pandas as pd
import patsy
from sklearn.linear_model import LogisticRegression

from comun import Cronometro, guardar_json
from src.bloque_b import dir_resultados
from src.bloque_b.datos import cargar_megacohorte_extendida, recodificar_agua_inodoro_v2
from src.bloque_b.especificaciones import ETIQUETAS, TRATAMIENTOS, especificacion
from src.bloque_b.wls import poblacion

reloj = Cronometro()
OUT = dir_resultados("B19")
df = cargar_megacohorte_extendida()
v2 = recodificar_agua_inodoro_v2(df)
d2 = df.copy()
d2["water_piped"] = v2["water_piped_v2"]
d2["toilet_flush"] = v2["toilet_flush_v2"]


def fila(base, t, codificacion):
    esp = especificacion(t, "victora")
    sub = poblacion(base, esp)
    trat = sub[t].values.astype(int)
    X = patsy.dmatrix(" + ".join(esp.controles), sub, return_type="dataframe").values
    ps = LogisticRegression(max_iter=5000).fit(X, trat).predict_proba(X)[:, 1]
    tr, co = ps[trat == 1], ps[trat == 0]
    lo, hi = max(tr.min(), co.min()), min(tr.max(), co.max())
    return {"intervencion": t, "etiqueta": ETIQUETAS[t], "codificacion": codificacion,
            "poblacion": esp.poblacion, "n": int(len(sub)),
            "paises": int(sub["country_code"].nunique()),
            "cobertura_ponderada_pct": float(np.average(sub[t], weights=sub["sample_weight"]) * 100),
            "soporte_comun_pct": float(np.mean((ps >= lo) & (ps <= hi)) * 100),
            "ps_min": float(ps.min()), "ps_max": float(ps.max()),
            "n_controles": len(esp.controles)}


filas = [fila(df, t, "original") for t in TRATAMIENTOS]
filas += [fila(d2, t, "armonizada_B7") for t in ("water_piped", "toilet_flush")]
res = pd.DataFrame(filas)
res.to_csv(OUT / "cobertura_soporte_comun_B19.csv", index=False, float_format="%.4f")
guardar_json({"filas": len(res), "tiempo_s": reloj()}, OUT / "B19_resumen.json")
print(res.to_string(index=False))
