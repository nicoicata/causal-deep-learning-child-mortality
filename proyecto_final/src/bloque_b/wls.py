"""
Estimación WLS (modelo lineal de probabilidad ponderado) con errores agrupados por conglomerado.

Replica la mecánica del cuaderno 05 (``smf.wls`` con ``sample_weight`` y ``cov_type="cluster"``)
sobre una ``Especificacion`` de ``especificaciones.py``.
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf

from .especificaciones import Especificacion, PERINATALES, especificacion


def poblacion(df: pd.DataFrame, esp: Especificacion) -> pd.DataFrame:
    """Población diana (máscara) y casos completos en las columnas de la especificación."""
    if esp.poblacion == "multiparas":
        sub = df[df["is_firstborn"] == 0]
    elif esp.poblacion == "clinica_5":
        sub = df[df["country_code"] != "BR"]
    else:
        sub = df
    return sub.dropna(subset=esp.columnas()).copy()


def ajustar(sub: pd.DataFrame, esp: Especificacion, desenlace: Optional[str] = None):
    return smf.wls(esp.formula(desenlace), data=sub, weights=sub[esp.peso]).fit(
        cov_type="cluster", cov_kwds={"groups": sub[esp.cluster].values})


def resumen(modelo, esp: Especificacion, sub: pd.DataFrame) -> Dict:
    t = esp.tratamiento
    b, se = float(modelo.params[t]), float(modelo.bse[t])
    lo, hi = modelo.conf_int().loc[t]
    return {
        "intervencion": t,
        "ajuste": esp.ajuste,
        "poblacion": esp.poblacion,
        "n": int(len(sub)),
        "n_conglomerados": int(sub[esp.cluster].nunique()),
        "ate": b,
        "ate_permil": b * 1000.0,
        "vidas_por_1000": -b * 1000.0,
        "ee_permil": se * 1000.0,
        "ic95_vidas_inf": -float(hi) * 1000.0,
        "ic95_vidas_sup": -float(lo) * 1000.0,
        "p_valor": float(modelo.pvalues[t]),
        "t": float(modelo.tvalues[t]),
        "gl_residuales": float(modelo.df_resid),
        "formula": esp.formula(),
        "cluster": esp.cluster,
    }


def estimar(df: pd.DataFrame, t: str, ajuste: str = "victora", esp: Optional[Especificacion] = None,
            **kw) -> Dict:
    esp = esp or especificacion(t, ajuste, **kw)
    sub = poblacion(df, esp)
    m = ajustar(sub, esp)
    out = resumen(m, esp, sub)
    out["_modelo"], out["_sub"], out["_esp"] = m, sub, esp
    return out


def cotas_faltantes(df: pd.DataFrame, t: str, ajuste: str = "victora") -> Dict:
    """Escenarios de datos ausentes del tratamiento perinatal: excluir, imputar 0 e imputar 1.

    Igual que el cuaderno 05 (TODO 5.2.5): solo se imputa el tratamiento; las filas con NaN en
    los controles se excluyen en los tres escenarios.
    """
    assert t in PERINATALES
    esp = especificacion(t, ajuste)
    base = df[df["country_code"] != "BR"] if esp.poblacion == "clinica_5" else df
    # En la especificación jerárquica, los perinatales previos son controles. Los faltantes del parto
    # faltan también en control prenatal y antitetánica (B3), así que la eliminación de casos
    # incompletos los sacaría a todos. Para que las cotas asignen esos nacimientos por completo a
    # «sin atención» o a «con atención», en cada escenario se imputa con el mismo valor el
    # tratamiento y los controles perinatales faltantes.
    ctrl_peri = [c for c in esp.controles if c in PERINATALES]
    imputar = [t] + ctrl_peri
    otras = [c for c in esp.columnas() if c not in imputar]
    base = base.dropna(subset=otras)
    nan_mask = base[t].isna()
    filas = {"intervencion": t, "ajuste": ajuste, "n_faltantes": int(nan_mask.sum()),
             "muertes_en_faltantes": int(base.loc[nan_mask, "infant_mortality"].sum()),
             "controles_perinatales_imputados": ",".join(ctrl_peri)}
    for nombre, valor in (("excluir", None), ("imputar_0", 0.0), ("imputar_1", 1.0)):
        d = base.dropna(subset=imputar) if valor is None else base.assign(
            **{c: base[c].fillna(valor) for c in imputar})
        m = ajustar(d, esp)
        filas[f"{nombre}_vidas"] = -float(m.params[t]) * 1000.0
        filas[f"{nombre}_ee"] = float(m.bse[t]) * 1000.0
        filas[f"{nombre}_n"] = int(len(d))
    filas["brecha_vidas"] = filas["imputar_0_vidas"] - filas["imputar_1_vidas"]
    return filas


def publico(r: Dict) -> Dict:
    """Quita los objetos internos para serializar."""
    return {k: v for k, v in r.items() if not k.startswith("_")}
