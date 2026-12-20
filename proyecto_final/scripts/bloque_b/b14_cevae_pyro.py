"""B14 actualización por ajuste de B13: CEVAE de Pyro en los 4 escenarios del banco semisintético.

- Solo se entrena el CEVAE de Pyro (pyro.contrib.cevae 1.9.2, configuración de src/bloque_b/cevae_pyro.py),
  R réplicas por escenario, con las mismas semillas de simulación que B14 (20261125 + r) y semilla 42.
- El WLS y TARNet NO se vuelven a correr: se reutilizan sus réplicas (semisintetico_replicas_B14.csv para los
  escenarios 1-3 y semisintetico_replicas_B14_escenario4.csv para el 4). El CEVAE propio se conserva como
  «CEVAE_propio_historico».
- IC del CEVAE de Pyro: bootstrap por conglomerado sobre los ITE fijos (B = 100), como los otros estimadores.
Uso: .venv/Scripts/python.exe scripts/bloque_b/b14_cevae_pyro.py [R]
"""
import multiprocessing as mp
import sys
import time

import numpy as np
import pandas as pd

from comun import Cronometro, guardar_json

SEMILLA_BASE = 20261125
ESCENARIOS = ["sin_confusion", "confusion_observada", "confusion_no_observada", "no_lineal"]


def _tarea(args):
    escenario, r = args
    from src.bloque_b.cevae_pyro import entrenar_pyro_matriz
    from src.bloque_b.datos import cargar_megacohorte_extendida
    from src.bloque_b.semisintetico import _boot_media, columnas_ajuste, simular
    global _DF
    if "_DF" not in globals():
        _DF = cargar_megacohorte_extendida()
    df = _DF
    t0 = time.time()
    modo = {"sin_confusion": "sin_confusion", "no_lineal": "no_lineal"}.get(escenario, "confusion")
    sim = simular(df, modo, SEMILLA_BASE + r)
    cols = columnas_ajuste(sim["z"], omitir_educacion=(escenario == "confusion_no_observada"))
    w, g = df["sample_weight"].values, df["country_cluster"].values
    res = entrenar_pyro_matriz(sim["z"][cols].values, sim["t"], sim["y"], w, g, 42, num_hilos=1)
    ite = res["_ite"]
    e = float(np.average(ite, weights=w))
    lo, hi = _boot_media(ite, w, g)
    print(f"{escenario:24s} réplica {r:2d}: CEVAE_pyro {e*1000:+.2f} ({time.time()-t0:.0f} s)", flush=True)
    return {"escenario": escenario, "replica": r, "estimador": "CEVAE_pyro", "estimado": e, "ic_inf": lo, "ic_sup": hi,
            "verdadero": sim["efecto_verdadero"], "tau_logit": sim["tau_logit"],
            "cobertura_tratamiento": sim["cobertura_t"], "mortalidad": sim["mortalidad"]}


if __name__ == "__main__":
    from src.bloque_b import dir_resultados
    R = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    reloj = Cronometro()
    OUT = dir_resultados("B14")
    tareas = [(e, r) for r in range(R) for e in ESCENARIOS]
    with mp.get_context("spawn").Pool(10) as pool:
        pyro_rep = pd.DataFrame(pool.map(_tarea, tareas, chunksize=1))
    previas = pd.concat([pd.read_csv(OUT / "semisintetico_replicas_B14.csv"),
                         pd.read_csv(OUT / "semisintetico_replicas_B14_escenario4.csv")], ignore_index=True)
    previas["estimador"] = previas["estimador"].replace({"CEVAE": "CEVAE_propio_historico"})
    rep = pd.concat([previas.drop(columns=["error", "cubre", "ancho"], errors="ignore"), pyro_rep], ignore_index=True)
    rep["error"] = rep["estimado"] - rep["verdadero"]
    rep["cubre"] = (rep["ic_inf"] <= rep["verdadero"]) & (rep["verdadero"] <= rep["ic_sup"])
    rep["ancho"] = rep["ic_sup"] - rep["ic_inf"]
    agg = rep.groupby(["escenario", "estimador"]).agg(
        replicas=("error", "size"), estimado_medio_permil=("estimado", lambda v: v.mean() * 1000),
        sesgo_permil=("error", lambda v: v.mean() * 1000), de_permil=("estimado", lambda v: v.std(ddof=1) * 1000),
        rmse_permil=("error", lambda v: np.sqrt((v ** 2).mean()) * 1000), cobertura_ic95=("cubre", "mean"),
        ancho_ic_medio_permil=("ancho", lambda v: v.mean() * 1000)).reset_index()
    agg["ee_montecarlo_sesgo_permil"] = agg["de_permil"] / np.sqrt(agg["replicas"])
    agg["ee_montecarlo_cobertura"] = np.sqrt(agg["cobertura_ic95"] * (1 - agg["cobertura_ic95"]) / agg["replicas"])
    pyro_rep.to_csv(OUT / "semisintetico_replicas_cevae_pyro_B14.csv", index=False, float_format="%.6f")
    agg.to_csv(OUT / "semisintetico_resumen_4_escenarios_B14.csv", index=False, float_format="%.4f")
    guardar_json({"replicas_cevae_pyro_por_escenario": R, "semilla_base": SEMILLA_BASE, "tiempo_s": reloj()},
                 OUT / "B14_cevae_pyro_resumen.json")
    pd.set_option("display.width", 250)
    print(agg.round(3).to_string(index=False))
    print("tiempo_s", reloj())
