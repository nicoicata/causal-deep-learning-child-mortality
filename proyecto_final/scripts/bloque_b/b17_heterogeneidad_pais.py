"""B17 (punto 1): heterogeneidad por país (Tabla 5.5 y Figura 5.3) con la especificación de Victora (B3).

Mismos países (6) e intervenciones (parto, espaciamiento y educación) que la tabla vigente (cuaderno 07,
celda 14, `country_heterogeneity_results.csv`).
- «vigente»: reproduce la fórmula del cuaderno 07 (controles del cuaderno 05, más C(childhood_residence)).
- «victora»: la especificación de B3, con la educación del ajuste de B2, estimada dentro de cada país.
  Se quita C(country_code), que es constante dentro del país; C(country_region) queda como efecto fijo de región.
Errores agrupados por `country_cluster` (país_v001) en las dos. Pesos `sample_weight`.
Uso: .venv/Scripts/python.exe scripts/bloque_b/b17_heterogeneidad_pais.py
"""
import pandas as pd

from comun import Cronometro, guardar_json

PAISES = ["BO", "CO", "PE", "DR", "GU", "BR"]
INTERV = ["delivery_skilled", "optimal_birth_spacing", "treatment_maternal_edu"]
BASE_NB07 = ["household_assets_score", "urban_residence", "mother_age", "mother_birth_year", "child_female",
             "partner_agricultural"]


def esp_vigente(t, sub):
    from src.bloque_b.especificaciones import Especificacion
    ctrl = BASE_NB07 + (["birth_order", "previous_child_deaths"] if t == "optimal_birth_spacing" else [])
    if sub["childhood_residence"].dropna().nunique() > 1:
        ctrl = ctrl + ["C(childhood_residence)"]
    pob = "multiparas" if t == "optimal_birth_spacing" else "todos"
    return Especificacion(t, ctrl, pob, "country_cluster", "vigente_nb07")


def esp_victora(t):
    from src.bloque_b.especificaciones import Especificacion, especificacion
    base = especificacion(t, "victora")
    ctrl = [c for c in base.controles if c != "C(country_code)"]
    return Especificacion(t, ctrl, base.poblacion, base.cluster, "victora_pais"), base


if __name__ == "__main__":
    from src.bloque_b import dir_resultados
    from src.bloque_b.datos import cargar_megacohorte_extendida
    from src.bloque_b.especificaciones import ETIQUETAS
    from src.bloque_b.wls import estimar
    reloj = Cronometro()
    OUT = dir_resultados("B17")
    df = cargar_megacohorte_extendida()
    filas, formulas = [], {}
    for p in PAISES:
        g = df[df["country_code"] == p]
        for t in INTERV:
            fila = {"pais": p, "intervencion": t, "etiqueta": ETIQUETAS[t]}
            if t == "delivery_skilled" and p == "BR":   # Brasil no tiene el módulo de atención (m3)
                filas.append({**fila, "nota": "no disponible: Brasil no mide m3"})
                continue
            for nombre, esp in [("vigente", esp_vigente(t, g)), ("victora", esp_victora(t)[0])]:
                r = estimar(g, t, esp=esp)
                fila.update({f"{nombre}_n": r["n"], f"{nombre}_conglomerados": r["n_conglomerados"],
                             f"{nombre}_vidas": r["vidas_por_1000"], f"{nombre}_ee": r["ee_permil"],
                             f"{nombre}_ic_inf": r["ic95_vidas_inf"], f"{nombre}_ic_sup": r["ic95_vidas_sup"],
                             f"{nombre}_p": r["p_valor"]})
                formulas[f"{nombre}|{t}"] = r["formula"]
            fila["diferencia_vidas"] = fila["victora_vidas"] - fila["vigente_vidas"]
            filas.append(fila)
    t = pd.DataFrame(filas)
    # Verificación contra el artefacto vigente del cuaderno 07 (solo lectura)
    from src.config import PROCESSED_DIR
    ref = pd.read_csv(PROCESSED_DIR / "country_heterogeneity_results.csv")
    ref = ref.rename(columns={"Código": "pais", "Variable": "intervencion"})
    ref["vidas_cuaderno07"] = -ref["ATE WLS (‰)"]
    t = t.merge(ref[["pais", "intervencion", "vidas_cuaderno07"]], on=["pais", "intervencion"], how="left")
    t["reproduce_vigente"] = ((t["vigente_vidas"] - t["vidas_cuaderno07"]).abs() < 0.005).where(t["vigente_vidas"].notna())
    t.to_csv(OUT / "heterogeneidad_pais_B17.csv", index=False, float_format="%.4f")
    guardar_json({"formulas": formulas, "reproduce_vigente_todas": bool(t["reproduce_vigente"].dropna().astype(bool).all()),
                  "celdas_estimadas": int(t["vigente_vidas"].notna().sum()),
                  "tiempo_s": reloj()}, OUT / "B17_resumen.json")
    pd.set_option("display.width", 250)
    cols = ["pais", "intervencion", "vigente_n", "vigente_vidas", "vidas_cuaderno07", "victora_n", "victora_vidas",
            "victora_ic_inf", "victora_ic_sup", "victora_p", "diferencia_vidas", "reproduce_vigente"]
    print(t[cols].round(2).to_string(index=False))
    print("tiempo_s", reloj())
