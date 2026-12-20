"""B14 (punto 11): banco semisintético con efecto conocido (−20 por 1.000).

Covariables reales de la megacohorte; tratamiento y desenlace simulados en memoria (nada se guarda).
Tres escenarios × R réplicas; en cada réplica: WLS, Multi-Head TARNet de un cabezal y CEVAE (B13).
Se reportan sesgo, RMSE, cobertura del IC 95 % y ancho medio del IC por estimador y escenario.
Uso: .venv/Scripts/python.exe scripts/bloque_b/b14_semisintetico.py [R]
"""
import multiprocessing as mp
import sys
import time

import numpy as np
import pandas as pd

from comun import Cronometro, guardar_json

SEMILLA_BASE = 20261125
ESCENARIOS = ["sin_confusion", "confusion_observada", "confusion_no_observada"]
# Ajuste: «--escenario4» corre solo el escenario 4 no lineal (archivos con sufijo _escenario4)


def _tarea(args):
    escenario, r = args
    from src.bloque_b.datos import cargar_megacohorte_extendida
    from src.bloque_b.semisintetico import columnas_ajuste, est_cevae, est_tarnet, est_wls, simular
    global _DF
    if "_DF" not in globals():
        _DF = cargar_megacohorte_extendida()
    df = _DF
    t0 = time.time()
    modo = {"sin_confusion": "sin_confusion", "no_lineal": "no_lineal"}.get(escenario, "confusion")
    sim = simular(df, modo, SEMILLA_BASE + r)
    cols = columnas_ajuste(sim["z"], omitir_educacion=(escenario == "confusion_no_observada"))
    w, g = df["sample_weight"].values, df["country_cluster"].values
    out = []
    for nombre, f in (("WLS", est_wls), ("TARNet_1_cabezal", est_tarnet), ("CEVAE", est_cevae)):
        kw = {} if nombre == "WLS" else {"semilla": 42, "num_hilos": 2}
        e, lo, hi = f(sim["z"], sim["t"], sim["y"], w, g, cols, **kw)
        out.append({"escenario": escenario, "replica": r, "estimador": nombre, "estimado": e, "ic_inf": lo, "ic_sup": hi,
                    "verdadero": sim["efecto_verdadero"], "tau_logit": sim["tau_logit"],
                    "cobertura_tratamiento": sim["cobertura_t"], "mortalidad": sim["mortalidad"]})
    print(f"{escenario:24s} réplica {r:2d}: " + " | ".join(f"{o['estimador']} {o['estimado']*1000:+.2f}" for o in out)
          + f"  ({time.time()-t0:.0f} s)", flush=True)
    return out


if __name__ == "__main__":
    from src.bloque_b import dir_resultados
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    R = int(args[0]) if args else 20
    e4 = "--escenario4" in sys.argv
    esc = ["no_lineal"] if e4 else ESCENARIOS
    suf = "_escenario4" if e4 else ""
    reloj = Cronometro()
    OUT = dir_resultados("B14")
    tareas = [(e, r) for r in range(R) for e in esc]
    with mp.get_context("spawn").Pool(4) as pool:
        res = [x for lote in pool.map(_tarea, tareas, chunksize=1) for x in lote]
    rep = pd.DataFrame(res)
    rep["error"] = rep["estimado"] - rep["verdadero"]
    rep["cubre"] = (rep["ic_inf"] <= rep["verdadero"]) & (rep["verdadero"] <= rep["ic_sup"])
    rep["ancho"] = rep["ic_sup"] - rep["ic_inf"]
    agg = rep.groupby(["escenario", "estimador"]).agg(
        replicas=("error", "size"), verdadero_permil=("verdadero", lambda v: v.mean() * 1000),
        estimado_medio_permil=("estimado", lambda v: v.mean() * 1000),
        sesgo_permil=("error", lambda v: v.mean() * 1000), de_permil=("estimado", lambda v: v.std(ddof=1) * 1000),
        rmse_permil=("error", lambda v: np.sqrt((v ** 2).mean()) * 1000), cobertura_ic95=("cubre", "mean"),
        ancho_ic_medio_permil=("ancho", lambda v: v.mean() * 1000)).reset_index()
    agg["ee_montecarlo_sesgo_permil"] = agg["de_permil"] / np.sqrt(agg["replicas"])
    agg["ee_montecarlo_cobertura"] = np.sqrt(agg["cobertura_ic95"] * (1 - agg["cobertura_ic95"]) / agg["replicas"])
    rep.to_csv(OUT / f"semisintetico_replicas_B14{suf}.csv", index=False, float_format="%.6f")
    agg.to_csv(OUT / f"semisintetico_resumen_B14{suf}.csv", index=False, float_format="%.4f")
    guardar_json({"replicas_por_escenario": R, "semilla_base": SEMILLA_BASE, "efecto_verdadero_permil": -20.0,
                  "tiempo_s": reloj()}, OUT / f"B14_resumen{suf}.json")
    pd.set_option("display.width", 250)
    print(agg.round(3).to_string(index=False))
    print("tiempo_s", reloj())
