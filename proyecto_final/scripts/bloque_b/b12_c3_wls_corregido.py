"""B12 actualización por ajuste de B2: criterio C3 de la red frente al WLS corregido, sin reentrenar.

Lee las 10 semillas ya entrenadas (resultados_bloque_B/B12/tarnet_10_semillas_resumen_B12.csv) y el WLS de B3
actualizado (resultados_bloque_B/B3/comparacion_original_victora_B3.csv; educación +35,06 y alfabetización +20,77).
Para cada intervención y configuración indica si el WLS cae dentro del rango de semillas y dentro del IC 95 %
entre semillas (media ± t·DE/√10), con el WLS que usó B12 (primer B3) y con el corregido.
Uso: .venv/Scripts/python.exe scripts/bloque_b/b12_c3_wls_corregido.py
"""
import pandas as pd

from comun import Cronometro, guardar_json

if __name__ == "__main__":
    from src.bloque_b import dir_resultados
    reloj = Cronometro()
    OUT = dir_resultados("B12")
    red = pd.read_csv(OUT / "tarnet_10_semillas_resumen_B12.csv")
    wls = pd.read_csv(dir_resultados("B3") / "comparacion_original_victora_B3.csv").set_index("intervencion")
    t = red[["configuracion", "intervencion", "media", "de", "min", "max", "ic95_inf", "ic95_sup", "wls_B3_vidas"]].copy()
    t = t.rename(columns={"wls_B3_vidas": "wls_B12_usado"})
    t["wls_corregido"] = t["intervencion"].map(wls["victora_vidas"])
    for c in ["wls_B12_usado", "wls_corregido"]:
        t[f"{c}_en_rango"] = (t["min"] <= t[c]) & (t[c] <= t["max"])
        t[f"{c}_en_ic"] = (t["ic95_inf"] <= t[c]) & (t[c] <= t["ic95_sup"])
    t["red_menos_wls_corregido"] = t["media"] - t["wls_corregido"]
    t.to_csv(OUT / "criterio_C3_wls_corregido_B12.csv", index=False, float_format="%.4f")
    conteo = t.groupby("configuracion")[[c for c in t.columns if c.endswith(("_en_rango", "_en_ic"))]].sum().astype(int)
    guardar_json({"conteos_de_8": conteo.to_dict(orient="index"), "tiempo_s": reloj()},
                 OUT / "B12_c3_wls_corregido_resumen.json")
    pd.set_option("display.width", 250)
    print(t.round(2).to_string(index=False))
    print(conteo)
