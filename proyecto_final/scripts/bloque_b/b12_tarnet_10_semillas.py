"""B12 (punto 16): corrida final de Multi-Head TARNet con 10 semillas (B8-B11 activos).

- 10 semillas (B1): [42, 123, 456, 789, 1011, 2024, 3033, 4044, 5055, 6066]; la original primero.
  Con la partición agrupada (B10), cada semilla cambia también la partición entrenamiento/validación.
- Por intervención: media, DE, rango e IC 95 % t de la media entre semillas; frente a la corrida
  original publicada (semilla 42, opciones apagadas) y frente a la configuración original con las
  mismas 10 semillas (para separar el efecto de B8-B11 del ruido de semilla).
- Criterios de la Tabla 5.8 para la red:
  C2 suma de aislados frente a basal y efecto conjunto; C3 comparación con el WLS de B3 (otro
  estimando: se reporta, no se usa para validar); C5 estabilidad entre semillas y particiones;
  C4 (antes «no evaluado»): placebo (8 tratamientos permutados, 3 semillas), confusor aleatorio
  N(0, 1) como entrada extra (semilla 42) y 5 submuestras del 80 % estratificadas por el desenlace.
- B21: la configuración final (``final_B21``) quita además ``mother_currently_working`` (v714, medida en
  la entrevista; fuga del desenlace). ``final_B8_B11`` (con v714) se conserva como referencia; C2 y C4
  se calculan sobre ``final_B21``.
"""
import numpy as np
import pandas as pd
from scipy import stats

from comun import Cronometro, guardar_json
from src.bloque_b import SEMILLAS_B12_B13, dir_artefactos, dir_resultados
from src.bloque_b.datos import cargar_megacohorte_extendida
from src.bloque_b.tarnet import TRATAMIENTOS_RED, OpcionesRed, entrenar, plausibilidad_c2

reloj = Cronometro()
OUT = dir_resultados("B12")
ART = dir_artefactos()
df = cargar_megacohorte_extendida()
FINAL = OpcionesRed(pais=True, mascara_primogenitos=True, particion="conglomerado", indicadores_faltantes=True,
                    sin_post_desenlace=True)
CON_V714 = OpcionesRed(pais=True, mascara_primogenitos=True, particion="conglomerado", indicadores_faltantes=True)
ORIG = OpcionesRed()

filas, c2 = [], []
for nombre, op in (("final_B21", FINAL), ("final_B8_B11", CON_V714), ("original", ORIG)):
    for s in SEMILLAS_B12_B13:
        r = entrenar(df, op, semilla=s, ruta_pesos=ART / f"tarnet_B12_{nombre}_seed{s}_v2.pt")
        p = plausibilidad_c2(r)
        c2.append({"configuracion": nombre, "semilla": s, **p})
        for t in TRATAMIENTOS_RED:
            filas.append({"configuracion": nombre, "semilla": s, "intervencion": t, **r["efectos"][t],
                          "mejor_epoca": r["mejor_epoca"], "auc_val": r["auc_val"], "perdida_val": r["mejor_perdida_val"]})
        print(f"{nombre:13s} semilla {s:5d} época {r['mejor_epoca']:2d} AUC {r['auc_val']:.4f} "
              f"esp {r['efectos']['optimal_birth_spacing']['cde_vidas']:+.2f} [{reloj()} s]")
por_semilla = pd.DataFrame(filas)


def resumir(g):
    v = g["cde_vidas"].values
    n = len(v)
    m, sd = v.mean(), v.std(ddof=1)
    h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
    return pd.Series({"media": m, "de": sd, "min": v.min(), "max": v.max(), "ic95_inf": m - h, "ic95_sup": m + h,
                      "aislado_media": g["aislado_vidas"].mean(), "aislado_de": g["aislado_vidas"].std(ddof=1),
                      "signo_estable": bool((v > 0).all() or (v < 0).all())})


resumen = por_semilla.groupby(["configuracion", "intervencion"]).apply(resumir, include_groups=False).reset_index()
VIGENTE = {"optimal_birth_spacing": 58.65, "tetanus_prenatal": 23.96, "delivery_skilled": 16.54, "water_piped": 15.01,
           "maternal_literacy": 11.43, "treatment_maternal_edu": 8.04, "prenatal_skilled": 4.34, "toilet_flush": -6.29}
resumen["vigente_seed42"] = resumen["intervencion"].map(VIGENTE)
wls = pd.read_csv(dir_resultados("B3") / "comparacion_original_victora_B3.csv").set_index("intervencion")
resumen["wls_B3_vidas"] = resumen["intervencion"].map(wls["victora_vidas"])

# C4 para la red (configuración final)
rng = np.random.default_rng(42)
c4 = []
for s in SEMILLAS_B12_B13[:3]:
    dp = df.copy()
    for t in TRATAMIENTOS_RED:
        ok = dp[t].notna().values
        dp.loc[ok, t] = rng.permutation(dp.loc[ok, t].values)
    r = entrenar(dp, FINAL, semilla=s, ruta_pesos=ART / f"tarnet_B12_placebo_seed{s}_v3.pt")
    for t in TRATAMIENTOS_RED:
        c4.append({"prueba": "placebo", "replica": s, "intervencion": t, "cde_vidas": r["efectos"][t]["cde_vidas"]})
dr = df.assign(ruido_n01=np.random.default_rng(42).standard_normal(len(df)))
r = entrenar(dr, FINAL, semilla=42, ruta_pesos=ART / "tarnet_B12_confusor_seed42_v3.pt", covariables_extra=["ruido_n01"])
for t in TRATAMIENTOS_RED:
    c4.append({"prueba": "confusor_aleatorio", "replica": 42, "intervencion": t, "cde_vidas": r["efectos"][t]["cde_vidas"]})
for k in range(5):
    idx = []
    for y in (0, 1):
        pool = df.index[df["infant_mortality"] == y].values
        idx.append(rng.choice(pool, size=int(0.8 * len(pool)), replace=False))
    sub = df.loc[np.sort(np.concatenate(idx))].reset_index(drop=True)
    r = entrenar(sub, FINAL, semilla=42, ruta_pesos=ART / f"tarnet_B12_submuestra{k}_v3.pt")
    for t in TRATAMIENTOS_RED:
        c4.append({"prueba": "submuestra_80", "replica": k, "intervencion": t, "cde_vidas": r["efectos"][t]["cde_vidas"]})
c4 = pd.DataFrame(c4)
base42 = por_semilla[(por_semilla.configuracion == "final_B21") & (por_semilla.semilla == 42)].set_index("intervencion")["cde_vidas"]
c4r = c4.groupby(["prueba", "intervencion"])["cde_vidas"].agg(["mean", "std", "min", "max"]).reset_index()
c4r["final_seed42"] = c4r["intervencion"].map(base42)

por_semilla.to_csv(OUT / "tarnet_por_semilla_B12.csv", index=False, float_format="%.4f")
resumen.to_csv(OUT / "tarnet_10_semillas_resumen_B12.csv", index=False, float_format="%.4f")
pd.DataFrame(c2).to_csv(OUT / "criterio_C2_por_semilla_B12.csv", index=False, float_format="%.4f")
c4.to_csv(OUT / "criterio_C4_red_replicas_B12.csv", index=False, float_format="%.4f")
c4r.to_csv(OUT / "criterio_C4_red_resumen_B12.csv", index=False, float_format="%.4f")
guardar_json({"semillas": SEMILLAS_B12_B13, "final": FINAL.etiqueta(), "tiempo_s": reloj()}, OUT / "B12_resumen.json")
pd.set_option("display.width", 250)
print(resumen.round(2).to_string(index=False))
print(pd.DataFrame(c2).groupby("configuracion").agg(["mean", "std"]).round(2).T.to_string())
print(c4r.round(2).to_string(index=False))
print("tiempo_s", reloj())
