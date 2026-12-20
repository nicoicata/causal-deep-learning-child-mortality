"""B4 (punto 9): diferencias entre intervenciones con bootstrap por conglomerado conjunto — versión del ajuste.

Ajuste pedido por el usuario: B = 1.000 remuestreos (semilla 42), con la educación corregida (ajuste de B2).
Mismos remuestreos para las 8 intervenciones; 28 diferencias por pares con IC 95 % percentil y p de Holm.
Dos ordenamientos:
  (a) sin agua ni inodoro (como la Tabla 5.4 vigente), sobre la base original;
  (b) con las 8 intervenciones y agua e inodoro armonizados (B7), que reemplaza el ordenamiento de B7
      (calculado con B = 100 y la educación anterior).
Uso: .venv/Scripts/python.exe scripts/bloque_b/b4_diferencias.py [B]
"""
import sys

import pandas as pd

from comun import Cronometro, guardar_json
from src.bloque_b import dir_resultados
from src.bloque_b.bootstrap import bootstrap_conjunto, diferencias_por_pares, niveles
from src.bloque_b.datos import cargar_megacohorte_extendida, recodificar_agua_inodoro_v2
from src.bloque_b.especificaciones import ETIQUETAS, TRATAMIENTOS

B = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
reloj = Cronometro()
OUT = dir_resultados("B4")
df = cargar_megacohorte_extendida()
v2 = recodificar_agua_inodoro_v2(df)
d2 = df.assign(water_piped=v2["water_piped_v2"], toilet_flush=v2["toilet_flush_v2"])
ordenables = [t for t in TRATAMIENTOS if t not in ("water_piped", "toilet_flush")]

salida = {}
for nombre, base, incluir in (("sin_agua_inodoro", df, ordenables), ("con_8_armonizadas", d2, TRATAMIENTOS)):
    res = bootstrap_conjunto(base, incluir, "victora", n_boot=B, semilla=42)
    pares = diferencias_por_pares(res)
    niv, tras = niveles(res["puntual"], pares, incluir, "significativa_ic95")
    niv_h, tras_h = niveles(res["puntual"], pares, incluir, "significativa_holm")
    tabla = pd.DataFrame({
        "intervencion": incluir, "etiqueta": [ETIQUETAS[t] for t in incluir],
        "vidas_puntual": [res["puntual"][t] for t in incluir],
        "ee_boot": [res["replicas"][t].std(ddof=1) for t in incluir],
        "ic95_boot_inf": [res["replicas"][t].quantile(0.025) for t in incluir],
        "ic95_boot_sup": [res["replicas"][t].quantile(0.975) for t in incluir],
        "nivel_ic95": [niv.get(t) for t in incluir], "nivel_holm": [niv_h.get(t) for t in incluir],
    }).sort_values("vidas_puntual", ascending=False)
    tabla.to_csv(OUT / f"efectos_y_niveles_{nombre}_B4.csv", index=False, float_format="%.4f")
    pares.to_csv(OUT / f"diferencias_por_pares_{nombre}_B4.csv", index=False, float_format="%.4f")
    salida[nombre] = {"niveles_ic95": niv, "traslapes_ic95": tras, "niveles_holm": niv_h, "traslapes_holm": tras_h}
    print(f"\n=== {nombre} ===")
    print(tabla.round(2).to_string(index=False))
    print("traslapes IC:", tras, "\ntraslapes Holm:", tras_h)

guardar_json({"n_boot": B, "semilla": 42, "unidad": "country_cluster", **salida, "tiempo_s": reloj()},
             OUT / "B4_resumen.json")
print("tiempo_s", reloj())
