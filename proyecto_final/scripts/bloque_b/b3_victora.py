"""B3 (punto 1): conjuntos de ajuste por intervención según Victora et al. (1997).

- Estima las 8 intervenciones con ``ajuste="victora"`` (especificación principal) y con
  ``ajuste="original"`` (Tabla 5.2 vigente), más la original con el conglomerado único para separar
  el efecto de corregir el agrupamiento (B1, D1) del efecto de cambiar los controles.
- Rangos de datos faltantes perinatales (excluir / imputar 0 / imputar 1) con las dos especificaciones.
- Refutación (placebo, confusor, submuestreo, control negativo con Bonferroni de 8) y valores E / RV
  sobre la especificación nueva.
- Produce tabla_controles_por_intervencion.csv (pasa a la tesis en el Bloque D).
"""
from dataclasses import replace

import pandas as pd

from comun import Cronometro, guardar_json
from src.bloque_b import dir_resultados
from src.bloque_b.datos import cargar_megacohorte_extendida
from src.bloque_b.especificaciones import ETIQUETAS, PERINATALES, TRATAMIENTOS, especificacion, tabla_controles
from src.bloque_b.refutacion import bateria
from src.bloque_b.wls import cotas_faltantes, estimar, publico

reloj = Cronometro()
OUT = dir_resultados("B3")
df = cargar_megacohorte_extendida()

tabla_controles().to_csv(OUT / "tabla_controles_por_intervencion.csv", index=False)

victora, comparacion, refut = [], [], []
for t in TRATAMIENTOS:
    rv = estimar(df, t, "victora")
    ro = estimar(df, t, "original")
    ru = estimar(df, t, esp=replace(especificacion(t, "original"), cluster="country_cluster",
                                     ajuste="original_cluster_unico"))
    victora.append({**publico(rv), "etiqueta": ETIQUETAS[t], "notas": " ".join(rv["_esp"].notas)})
    comparacion.append({
        "intervencion": t, "etiqueta": ETIQUETAS[t],
        "original_n": ro["n"], "original_vidas": ro["vidas_por_1000"], "original_ee": ro["ee_permil"],
        "original_ic": f"[{ro['ic95_vidas_inf']:.2f}; {ro['ic95_vidas_sup']:.2f}]",
        "original_cluster_unico_ee": ru["ee_permil"],
        "original_cluster_unico_ic": f"[{ru['ic95_vidas_inf']:.2f}; {ru['ic95_vidas_sup']:.2f}]",
        "victora_poblacion": rv["poblacion"], "victora_n": rv["n"], "victora_vidas": rv["vidas_por_1000"],
        "victora_ee": rv["ee_permil"], "victora_ic": f"[{rv['ic95_vidas_inf']:.2f}; {rv['ic95_vidas_sup']:.2f}]",
        "victora_p": rv["p_valor"], "diferencia_vidas": rv["vidas_por_1000"] - ro["vidas_por_1000"],
        "n_controles_original": len(ro["_esp"].controles), "n_controles_victora": len(rv["_esp"].controles),
    })
    b = bateria(rv["_sub"], rv["_esp"], rv["_modelo"], n_pruebas_neg=len(TRATAMIENTOS))
    refut.append({"intervencion": t, "etiqueta": ETIQUETAS[t], "vidas_por_1000": rv["vidas_por_1000"], **b})
    print(f"{t:24s} original {ro['vidas_por_1000']:+7.2f}  victora {rv['vidas_por_1000']:+7.2f} "
          f"(EE {rv['ee_permil']:.2f}, N {rv['n']})  E={b['e_valor']:.2f}  placebo_p={b['placebo_p']:.4f}")

cotas = []
for t in PERINATALES:
    for aj in ("original", "victora"):
        cotas.append(cotas_faltantes(df, t, aj))

pd.DataFrame(victora).drop(columns=["formula"]).to_csv(OUT / "efectos_victora_B3.csv", index=False, float_format="%.4f")
pd.DataFrame(comparacion).to_csv(OUT / "comparacion_original_victora_B3.csv", index=False, float_format="%.4f")
pd.DataFrame(refut).to_csv(OUT / "refutacion_evalores_B3.csv", index=False, float_format="%.4f")
pd.DataFrame(cotas).to_csv(OUT / "cotas_faltantes_perinatales_B3.csv", index=False, float_format="%.4f")
guardar_json({"formulas_victora": {v["intervencion"]: v["formula"] for v in victora},
              "comparacion": comparacion, "cotas": cotas, "tiempo_s": reloj()}, OUT / "B3_resumen.json")
print(pd.DataFrame(cotas)[["intervencion", "ajuste", "n_faltantes", "excluir_vidas", "imputar_0_vidas",
                           "imputar_1_vidas"]].to_string(index=False))
print("tiempo_s", reloj())
