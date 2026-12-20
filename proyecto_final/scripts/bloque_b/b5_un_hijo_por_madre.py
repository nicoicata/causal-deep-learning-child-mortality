"""B5 (punto 13): sensibilidad con un hijo por madre (el nacimiento más reciente).

Repite las 8 estimaciones de B3 (ajuste="victora", errores por conglomerado único país_v001,
dentro del cual están anidadas todas las madres) sobre la submuestra con un solo nacimiento por
madre: el de mayor fecha (b3). En gemelos (misma fecha) se conserva el de mayor orden de nacimiento.
"""
import pandas as pd

from comun import Cronometro, guardar_json
from src.bloque_b import dir_resultados
from src.bloque_b.datos import cargar_megacohorte_extendida
from src.bloque_b.especificaciones import ETIQUETAS, TRATAMIENTOS
from src.bloque_b.wls import estimar


def un_hijo_por_madre(df: pd.DataFrame) -> pd.DataFrame:
    orden = df.sort_values(["mother_id", "birth_cmc", "birth_order"], kind="mergesort")
    return orden.groupby("mother_id", sort=False).tail(1).sort_index()


reloj = Cronometro()
OUT = dir_resultados("B5")
df = cargar_megacohorte_extendida()
uno = un_hijo_por_madre(df)
assert uno["mother_id"].is_unique and len(uno) == df["mother_id"].nunique()
assert (df.groupby("mother_id")["country_cluster"].nunique() == 1).all()

filas = []
for t in TRATAMIENTOS:
    a = estimar(df, t, "victora")
    b = estimar(uno, t, "victora")
    filas.append({"intervencion": t, "etiqueta": ETIQUETAS[t],
                  "B3_n": a["n"], "B3_vidas": a["vidas_por_1000"], "B3_ee": a["ee_permil"],
                  "B3_ic": f"[{a['ic95_vidas_inf']:.2f}; {a['ic95_vidas_sup']:.2f}]",
                  "B5_n": b["n"], "B5_conglomerados": b["n_conglomerados"], "B5_vidas": b["vidas_por_1000"],
                  "B5_ee": b["ee_permil"], "B5_ic": f"[{b['ic95_vidas_inf']:.2f}; {b['ic95_vidas_sup']:.2f}]",
                  "B5_p": b["p_valor"], "diferencia": b["vidas_por_1000"] - a["vidas_por_1000"],
                  "B3_dentro_de_IC_B5": bool(b["ic95_vidas_inf"] <= a["vidas_por_1000"] <= b["ic95_vidas_sup"])})
    print(f"{t:24s} B3 {a['vidas_por_1000']:+7.2f} (N {a['n']})   B5 {b['vidas_por_1000']:+7.2f} (N {b['n']}, EE {b['ee_permil']:.2f})")

muestra = {
    "nacimientos": int(len(df)), "madres": int(df["mother_id"].nunique()), "muestra_un_hijo": int(len(uno)),
    "hijos_por_madre": {int(k): int(v) for k, v in df.groupby("mother_id").size().value_counts().sort_index().items()},
    "gemelos_empatados_en_el_mas_reciente": int(
        df.groupby("mother_id")["birth_cmc"].transform("max").eq(df["birth_cmc"]).groupby(df["mother_id"]).sum().gt(1).sum()),
    "mortalidad_infantil_permil_total": float(df["infant_mortality"].mean() * 1000),
    "mortalidad_infantil_permil_un_hijo": float(uno["infant_mortality"].mean() * 1000),
    "primogenitos_pct_total": float(df["is_firstborn"].mean() * 100),
    "primogenitos_pct_un_hijo": float(uno["is_firstborn"].mean() * 100),
    "por_pais_un_hijo": uno["country_code"].value_counts().sort_index().to_dict(),
}
pd.DataFrame(filas).to_csv(OUT / "un_hijo_por_madre_B5.csv", index=False, float_format="%.4f")
guardar_json({"muestra": muestra, "efectos": filas, "tiempo_s": reloj()}, OUT / "B5_resumen.json")
print(muestra)
print("tiempo_s", reloj())
