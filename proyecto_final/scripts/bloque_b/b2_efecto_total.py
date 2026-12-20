"""B2 (punto 2): efecto total de la educación y la alfabetización maternas — versión del ajuste.

Especificación principal (ajuste pedido por el usuario): solo variables de la madre previas a su
escolaridad.
- educación: C(country_code) + mother_birth_year + C(childhood_residence) + child_female + is_twin
  (sin orden de nacimiento, sin edad al parto y sin año de nacimiento del niño, que son posteriores
  a la educación o la reproducen);
- alfabetización: lo mismo + educación materna.
Sensibilidades: + edad de la madre; + orden de nacimiento; con país-región; y la especificación del
primer B2 (commit 68ad0be). Se corre la batería de refutación, los valores E y los RV sobre la
especificación principal, y se compara con el +33,69 vigente y con la Tabla 5.2 (+28,36 y +24,95).

Salidas (agregadas): resultados_bloque_B/B2/*.csv y B2_resumen.json.
"""
import pandas as pd

from comun import Cronometro, guardar_json
from src.bloque_b import dir_resultados
from src.bloque_b.datos import cargar_megacohorte_extendida
from src.bloque_b.especificaciones import B2_PRIMERA, ETIQUETAS, Especificacion, especificacion
from src.bloque_b.refutacion import bateria
from src.bloque_b.wls import estimar, publico

reloj = Cronometro()
OUT = dir_resultados("B2")
df = cargar_megacohorte_extendida()

filas, refut = [], []
df_nb04 = df.assign(childhood_residence=df["childhood_residence"].fillna(df["childhood_residence"].median()))
esp_nb04 = Especificacion("treatment_maternal_edu",
                          ["mother_birth_year", "mother_age", "C(childhood_residence)", "C(country_region)"],
                          "todos", "country_cluster", "nb04_vigente")
filas.append({**publico(estimar(df_nb04, "treatment_maternal_edu", esp=esp_nb04)),
              "especificacion": "Vigente cuaderno 04 (+33,69)"})

for t in ["treatment_maternal_edu", "maternal_literacy"]:
    filas.append({**publico(estimar(df, t, "original")), "especificacion": "Vigente Tabla 5.2 (condicional)"})
    rv = estimar(df, t, "victora")
    e = rv["_esp"]
    filas.append({**publico(rv), "especificacion": "B2 ajuste: efecto total (principal)"})
    variantes = {
        "Sensibilidad: + edad de la madre": e.controles + ["mother_age"],
        "Sensibilidad: + orden de nacimiento": e.controles + ["birth_order"],
        "Sensibilidad: con país-región": ["C(country_region)" if c == "C(country_code)" else c for c in e.controles],
        "Sensibilidad: especificación del primer B2 (68ad0be)": B2_PRIMERA[t],
    }
    for nombre, ctrl in variantes.items():
        r = estimar(df, t, esp=Especificacion(t, ctrl, e.poblacion, e.cluster, "victora_sensibilidad"))
        filas.append({**publico(r), "especificacion": nombre})
    b = bateria(rv["_sub"], e, rv["_modelo"], n_pruebas_neg=2)
    refut.append({"intervencion": t, "etiqueta": ETIQUETAS[t], "vidas_por_1000": rv["vidas_por_1000"],
                  "ee_permil": rv["ee_permil"], "n": rv["n"], **b})

tabla = pd.DataFrame(filas)
cols = ["especificacion", "intervencion", "ajuste", "n", "n_conglomerados", "vidas_por_1000", "ee_permil",
        "ic95_vidas_inf", "ic95_vidas_sup", "p_valor", "cluster", "formula"]
tabla[cols].to_csv(OUT / "efecto_total_educacion_alfabetizacion.csv", index=False, float_format="%.4f")
pd.DataFrame(refut).to_csv(OUT / "refutacion_evalores_B2.csv", index=False, float_format="%.4f")
guardar_json({"efectos": tabla[cols].to_dict("records"), "refutacion": refut, "tiempo_s": reloj()},
             OUT / "B2_resumen.json")
print(tabla[cols[:10]].to_string(index=False, float_format=lambda x: f"{x:.2f}"))
print(pd.DataFrame(refut).T.to_string())
print("tiempo_s", reloj())
