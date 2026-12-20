"""B13 ajuste: CEVAE de un tratamiento por intervención con pyro.contrib.cevae 1.9.2 (implementación de referencia).

Mismas covariables (controles de B3, con la educación del ajuste de B2, + indicadores de B11), misma partición
agrupada (B10, 70/15/15) y mismas 10 semillas que el CEVAE propio de B13. 80 entrenamientos en 10 procesos
de 1 hilo. Compara la media, la DE y el rango entre semillas con el WLS de B3 y con el CEVAE propio.
Uso: .venv/Scripts/python.exe scripts/bloque_b/b13_cevae_pyro.py [n_semillas]
"""
import multiprocessing as mp
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

from comun import Cronometro, guardar_json


def _trabajo(args):
    t, s = args
    from src.bloque_b.cevae_pyro import entrenar_cevae_pyro
    from src.bloque_b.datos import cargar_megacohorte_extendida
    global _DF
    if "_DF" not in globals():
        _DF = cargar_megacohorte_extendida()
    t0 = time.time()
    r = entrenar_cevae_pyro(_DF, t, s, num_hilos=1)
    r["tiempo_s"] = round(time.time() - t0, 1)
    print(f"{t:24s} semilla {s:5d} vidas {r['vidas_por_1000']:+7.2f} ({r['tiempo_s']} s)", flush=True)
    return r


if __name__ == "__main__":
    from src.bloque_b import SEMILLAS_B12_B13, dir_resultados
    from src.bloque_b.cevae_pyro import CONFIG_PYRO
    from src.bloque_b.especificaciones import ETIQUETAS, TRATAMIENTOS

    n_sem = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    semillas = SEMILLAS_B12_B13[:n_sem]
    reloj = Cronometro()
    OUT = dir_resultados("B13")
    tareas = [(t, s) for s in semillas for t in TRATAMIENTOS]
    with mp.get_context("spawn").Pool(10) as pool:
        por = pd.DataFrame(pool.map(_trabajo, tareas, chunksize=1))
    por.to_csv(OUT / "cevae_pyro_por_semilla_B13.csv", index=False, float_format="%.4f")

    wls = pd.read_csv(dir_resultados("B3") / "comparacion_original_victora_B3.csv").set_index("intervencion")
    ruta_propio = OUT / "cevae_resumen_B13.csv"
    propio = pd.read_csv(ruta_propio).set_index("intervencion") if ruta_propio.exists() else None
    filas = []
    for t in TRATAMIENTOS:
        v = por.loc[por.intervencion == t, "vidas_por_1000"].values
        m, sd, n = v.mean(), v.std(ddof=1), len(v)
        h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
        fila = {"intervencion": t, "etiqueta": ETIQUETAS[t], "n_semillas": n,
                "n": int(por.loc[por.intervencion == t, "n"].iloc[0]),
                "pyro_media": m, "pyro_de": sd, "pyro_min": v.min(), "pyro_max": v.max(),
                "pyro_ic95_inf": m - h, "pyro_ic95_sup": m + h,
                "pyro_signo_estable": bool((v > 0).all() or (v < 0).all()),
                "wls_B3": wls.loc[t, "victora_vidas"], "wls_B3_ic": wls.loc[t, "victora_ic"],
                "pyro_menos_wls": m - wls.loc[t, "victora_vidas"]}
        if propio is not None and t in propio.index:
            fila["propio_media"] = propio.loc[t, "media"]
            fila["propio_de"] = propio.loc[t, "de"]
            fila["pyro_menos_propio"] = m - propio.loc[t, "media"]
        filas.append(fila)
    resumen = pd.DataFrame(filas)
    resumen.to_csv(OUT / "cevae_pyro_resumen_B13.csv", index=False, float_format="%.4f")
    guardar_json({"semillas": semillas, "procesos": 10, "hilos_por_proceso": 1, "config_pyro": CONFIG_PYRO,
                  "pyro_version": __import__("pyro").__version__, "tiempo_s": reloj(),
                  "tiempo_medio_por_entrenamiento_s": float(por["tiempo_s"].mean())}, OUT / "B13_pyro_resumen.json")
    pd.set_option("display.width", 250)
    print(resumen.round(2).to_string(index=False))
    print("tiempo_s", reloj())
