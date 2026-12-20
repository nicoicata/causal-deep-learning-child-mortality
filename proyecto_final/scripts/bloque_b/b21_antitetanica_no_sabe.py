"""B21: sensibilidad de la antitetánica al «no sabe» de m1 (código 8).

La cohorte original (multicausal.py, sin modificar) codifica ``tetanus_prenatal = (m1 == 1)`` sobre todo
registro no NaN, así que el 8 («don't know» en los seis .frq) queda como «no vacunada». Este script no cambia
la estimación principal: con el WLS de Victora (B3) compara tres tratamientos del 8:
  - actual: 8 = no vacunada (como en la tesis);
  - excluido: se quitan los nacimientos con m1 = 8;
  - vacunada: 8 = vacunada (cota del lado opuesto).
Reporta también N y mortalidad infantil ponderada de cada código de m1 en la población de Victora.
Uso: .venv/Scripts/python.exe scripts/bloque_b/b21_antitetanica_no_sabe.py
"""
import numpy as np
import pandas as pd

from comun import Cronometro, guardar_json
from src.bloque_b import dir_resultados
from src.bloque_b.datos import cargar_megacohorte_extendida
from src.bloque_b.especificaciones import especificacion
from src.bloque_b.wls import ajustar, poblacion

reloj = Cronometro()
OUT = dir_resultados("B21")
df = cargar_megacohorte_extendida()
esp = especificacion("tetanus_prenatal", "victora")
sub = poblacion(df, esp)
w = sub["sample_weight"]

codigos = []
for cod in (1, 0, 8):
    m = sub["m1_raw"] == cod
    codigos.append({"m1": cod, "n": int(m.sum()), "pais": dict(sub.loc[m, "country_code"].value_counts()),
                    "mortalidad_infantil_permil": float(np.average(sub.loc[m, "infant_mortality"], weights=w[m]) * 1000)})

escenarios = {
    "actual_8_no_vacunada": sub,
    "excluido_8": sub[sub["m1_raw"] != 8],
    "8_vacunada": sub.assign(tetanus_prenatal=np.where(sub["m1_raw"] == 8, 1.0, sub["tetanus_prenatal"])),
}
filas = []
for nombre, s in escenarios.items():
    mod = ajustar(s, esp)
    b, se = float(mod.params["tetanus_prenatal"]), float(mod.bse["tetanus_prenatal"])
    lo, hi = mod.conf_int().loc["tetanus_prenatal"]
    filas.append({"escenario": nombre, "n": int(len(s)), "vidas_por_1000": -b * 1000, "ee_vidas": se * 1000,
                  "ic95_inf": -hi * 1000, "ic95_sup": -lo * 1000, "p_valor": float(mod.pvalues["tetanus_prenatal"])})
t = pd.DataFrame(filas)
t["diferencia_vs_actual"] = t["vidas_por_1000"] - t.loc[0, "vidas_por_1000"]
t.to_csv(OUT / "antitetanica_no_sabe_B21.csv", index=False, float_format="%.4f")
pd.DataFrame(codigos).to_csv(OUT / "antitetanica_codigos_m1_B21.csv", index=False, float_format="%.4f")
guardar_json({"n_no_sabe_cohorte": int((df["m1_raw"] == 8).sum()), "n_no_sabe_poblacion": codigos[2]["n"],
              "tiempo_s": reloj()}, OUT / "B21_resumen.json")
pd.set_option("display.width", 200)
print(pd.DataFrame(codigos).to_string(index=False))
print(t.round(3).to_string(index=False))
print("tiempo_s", reloj())
