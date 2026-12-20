"""B13 (punto 10): CEVAE estándar de un tratamiento (Louizos et al., 2017), entrenado por separado
para cada una de las 8 intervenciones, como análisis exploratorio.

- Covariables: conjunto de ajuste de B3 de cada intervención + indicadores de faltante (B11).
- Partición 70/15/15 agrupada por conglomerado único (B10).
- 10 semillas (B1); 80 entrenamientos repartidos en 4 procesos de 2 hilos.
- El CEVAE multitratamiento vigente (cuaderno 06 y multitreatment_cevae_best_weights.pt) no se toca.
Uso: .venv/Scripts/python.exe scripts/bloque_b/b13_cevae_por_intervencion.py
"""
import multiprocessing as mp
import time

import numpy as np
import pandas as pd
from scipy import stats

from comun import Cronometro, guardar_json

SEMILLAS = None


def _trabajo(args):
    t, s = args
    import torch
    from src.bloque_b import dir_artefactos
    from src.bloque_b.cevae import entrenar_cevae
    from src.bloque_b.datos import cargar_megacohorte_extendida
    global _DF
    if "_DF" not in globals():
        _DF = cargar_megacohorte_extendida()
    t0 = time.time()
    r = entrenar_cevae(_DF, t, s, num_hilos=2)
    torch.save(r.pop("_pesos"), dir_artefactos() / f"cevae_B13_{t}_seed{s}_v2.pt")
    r["tiempo_s"] = round(time.time() - t0, 1)
    print(f"{t:24s} semilla {s:5d} vidas {r['vidas_por_1000']:+7.2f} época {r['mejor_epoca']:3d}/{r['epoca_parada']:3d} "
          f"({r['tiempo_s']} s)", flush=True)
    return r


if __name__ == "__main__":
    from src.bloque_b import SEMILLAS_B12_B13, dir_resultados
    from src.bloque_b.especificaciones import ETIQUETAS, TRATAMIENTOS

    reloj = Cronometro()
    OUT = dir_resultados("B13")
    # Con argumentos (p. ej. «treatment_maternal_edu maternal_literacy») solo se reentrenan esas
    # intervenciones y sus filas reemplazan a las del CSV por semilla existente (actualización por ajuste).
    import sys
    solo = sys.argv[1:] or list(TRATAMIENTOS)
    tareas = [(t, s) for s in SEMILLAS_B12_B13 for t in solo]
    with mp.get_context("spawn").Pool(4) as pool:
        res = pool.map(_trabajo, tareas, chunksize=1)
    por = pd.DataFrame(res)
    previo = OUT / "cevae_por_semilla_B13.csv"
    if sys.argv[1:] and previo.exists():
        antes = pd.read_csv(previo)
        por = pd.concat([antes[~antes.intervencion.isin(solo)], por], ignore_index=True)
        por["_o"] = por.intervencion.map({t: i for i, t in enumerate(TRATAMIENTOS)})
        por = por.sort_values(["semilla", "_o"], key=lambda c: c.map({s: i for i, s in enumerate(SEMILLAS_B12_B13)})
                              if c.name == "semilla" else c).drop(columns="_o")
    por.to_csv(OUT / "cevae_por_semilla_B13.csv", index=False, float_format="%.4f")

    wls = pd.read_csv(dir_resultados("B3") / "comparacion_original_victora_B3.csv").set_index("intervencion")
    filas = []
    for t in TRATAMIENTOS:
        v = por.loc[por.intervencion == t, "vidas_por_1000"].values
        m, sd, n = v.mean(), v.std(ddof=1), len(v)
        h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
        filas.append({"intervencion": t, "etiqueta": ETIQUETAS[t], "n_semillas": n,
                      "n": int(por.loc[por.intervencion == t, "n"].iloc[0]),
                      "media": m, "de": sd, "min": v.min(), "max": v.max(), "ic95_inf": m - h, "ic95_sup": m + h,
                      "signo_estable": bool((v > 0).all() or (v < 0).all()),
                      "wls_B3": wls.loc[t, "victora_vidas"], "wls_B3_ic": wls.loc[t, "victora_ic"],
                      "diferencia_media_wls": m - wls.loc[t, "victora_vidas"]})
    resumen = pd.DataFrame(filas)
    resumen.to_csv(OUT / "cevae_resumen_B13.csv", index=False, float_format="%.4f")
    guardar_json({"semillas": SEMILLAS_B12_B13, "procesos": 4, "hilos_por_proceso": 2, "tiempo_s": reloj(),
                  "tiempo_medio_por_entrenamiento_s": float(por["tiempo_s"].mean())}, OUT / "B13_resumen.json")
    pd.set_option("display.width", 250)
    print(resumen.round(2).to_string(index=False))
    print("tiempo_s", reloj())
