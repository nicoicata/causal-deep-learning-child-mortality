"""B7 (punto 8): armonización de agua e inodoro con los códigos originales de v113 y v116.

1. Recodifica con ``recodificar_agua_inodoro_v2`` (src/bloque_b/datos.py) y cuenta cuántos
   nacimientos cambian de categoría por país, y cuánto cambia la muestra.
2. Vuelve a estimar agua e inodoro con la especificación de B3, más la sensibilidad que excluye
   «red pública fuera» de República Dominicana. Refutación y valores E sobre las dos.
3. Con la armonización aplicada de forma coherente en toda la base (agua e inodoro también como
   controles de las intervenciones posteriores), repite el bootstrap conjunto de B4 con las 8
   intervenciones y asigna niveles a agua e inodoro.
"""
import pandas as pd

from comun import Cronometro, guardar_json
from src.bloque_b import dir_resultados
from src.bloque_b.bootstrap import bootstrap_conjunto, diferencias_por_pares, niveles
from src.bloque_b.datos import cargar_megacohorte_extendida, recodificar_agua_inodoro_v2
from src.bloque_b.especificaciones import ETIQUETAS, TRATAMIENTOS
from src.bloque_b.refutacion import bateria
from src.bloque_b.wls import estimar, publico

reloj = Cronometro()
OUT = dir_resultados("B7")
df = cargar_megacohorte_extendida()
v2 = recodificar_agua_inodoro_v2(df)
v2_rd = recodificar_agua_inodoro_v2(df, rd_fuera_como_red=False)

# 1. Reclasificación y muestra
recod = []
for pais, g in df.groupby("country_code"):
    for orig, nuevo, nombre in (("water_piped", "water_piped_v2", "agua"), ("toilet_flush", "toilet_flush_v2", "inodoro")):
        n2 = v2.loc[g.index, nuevo]
        recod.append({"pais": pais, "variable": nombre, "n": len(g),
                      "cobertura_original_pct": float(g[orig].mean() * 100),
                      "cobertura_v2_pct": float(n2.mean() * 100),
                      "pasan_0_a_1": int(((g[orig] == 0) & (n2 == 1)).sum()),
                      "pasan_1_a_0": int(((g[orig] == 1) & (n2 == 0)).sum()),
                      "pasan_a_faltante": int(n2.isna().sum())})
recod = pd.DataFrame(recod)

# 2. Reestimación de agua e inodoro (B3) con la armonización
def con_v2(base, rec):
    d = base.copy()
    d["water_piped"] = rec["water_piped_v2"]
    d["toilet_flush"] = rec["toilet_flush_v2"]
    return d

d2, d2_rd = con_v2(df, v2), con_v2(df, v2_rd)
efectos, refut = [], []
for t in ("water_piped", "toilet_flush"):
    a = estimar(df, t, "victora")
    b = estimar(d2, t, "victora")
    c = estimar(d2_rd, t, "victora")
    efectos.append({"intervencion": t, "etiqueta": ETIQUETAS[t],
                    "B3_n": a["n"], "B3_vidas": a["vidas_por_1000"], "B3_ee": a["ee_permil"],
                    "B3_ic": f"[{a['ic95_vidas_inf']:.2f}; {a['ic95_vidas_sup']:.2f}]",
                    "v2_n": b["n"], "v2_vidas": b["vidas_por_1000"], "v2_ee": b["ee_permil"],
                    "v2_ic": f"[{b['ic95_vidas_inf']:.2f}; {b['ic95_vidas_sup']:.2f}]", "v2_p": b["p_valor"],
                    "v2_sin_rd_fuera_n": c["n"], "v2_sin_rd_fuera_vidas": c["vidas_por_1000"],
                    "v2_sin_rd_fuera_ic": f"[{c['ic95_vidas_inf']:.2f}; {c['ic95_vidas_sup']:.2f}]"})
    refut.append({"intervencion": t, **bateria(b["_sub"], b["_esp"], b["_modelo"], n_pruebas_neg=8)})

# Efecto colateral: las demás intervenciones usan agua e inodoro como controles
colateral = []
for t in TRATAMIENTOS:
    if t in ("water_piped", "toilet_flush"):
        continue
    a, b = estimar(df, t, "victora"), estimar(d2, t, "victora")
    colateral.append({"intervencion": t, "B3_vidas": a["vidas_por_1000"], "v2_vidas": b["vidas_por_1000"],
                      "B3_n": a["n"], "v2_n": b["n"], "diferencia": b["vidas_por_1000"] - a["vidas_por_1000"]})

# 3. Ordenamiento con las 8 intervenciones (bootstrap conjunto de B4 sobre la base armonizada)
res = bootstrap_conjunto(d2, TRATAMIENTOS, "victora", n_boot=100, semilla=42)
pares = diferencias_por_pares(res)
niv, tras = niveles(res["puntual"], pares, TRATAMIENTOS, "significativa_ic95")
niv_h, tras_h = niveles(res["puntual"], pares, TRATAMIENTOS, "significativa_holm")
orden = pd.DataFrame({"intervencion": TRATAMIENTOS, "vidas": [res["puntual"][t] for t in TRATAMIENTOS],
                      "ic95_boot_inf": [res["replicas"][t].quantile(0.025) for t in TRATAMIENTOS],
                      "ic95_boot_sup": [res["replicas"][t].quantile(0.975) for t in TRATAMIENTOS],
                      "nivel_ic95": [niv[t] for t in TRATAMIENTOS], "nivel_holm": [niv_h[t] for t in TRATAMIENTOS]}
                     ).sort_values("vidas", ascending=False)

recod.to_csv(OUT / "reclasificacion_por_pais_B7.csv", index=False, float_format="%.2f")
pd.DataFrame(efectos).to_csv(OUT / "agua_inodoro_armonizados_B7.csv", index=False, float_format="%.4f")
pd.DataFrame(refut).to_csv(OUT / "refutacion_evalores_agua_inodoro_B7.csv", index=False, float_format="%.4f")
pd.DataFrame(colateral).to_csv(OUT / "efecto_colateral_otras_intervenciones_B7.csv", index=False, float_format="%.4f")
orden.to_csv(OUT / "niveles_con_agua_inodoro_B7.csv", index=False, float_format="%.4f")
pares.to_csv(OUT / "diferencias_por_pares_B7.csv", index=False, float_format="%.4f")
guardar_json({"niveles_ic95": niv, "traslapes_ic95": tras, "niveles_holm": niv_h, "traslapes_holm": tras_h,
              "tiempo_s": reloj()}, OUT / "B7_resumen.json")
pd.set_option("display.width", 250)
print(recod.to_string(index=False))
print(pd.DataFrame(efectos).round(2).to_string(index=False))
print(pd.DataFrame(colateral).round(2).to_string(index=False))
print(orden.round(2).to_string(index=False))
print("traslapes", tras, "| holm", tras_h)
print(pd.DataFrame(refut)[["intervencion", "placebo_p", "placebo_z", "submuestreo_cv_pct", "neg_p", "e_valor", "e_valor_ic", "rv_pct"]].round(3).to_string(index=False))
print("tiempo_s", reloj())
