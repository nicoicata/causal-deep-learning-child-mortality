"""
Refutación y sensibilidad a la confusión no observada (cuaderno 07, aplicado a cualquier especificación).

Misma mecánica y mismos parámetros que el cuaderno 07:
- Placebo: 100 permutaciones del tratamiento en la matriz de diseño, WLS por mínimos cuadrados
  ponderados; p = (b + 1) / (M + 1) y Z = (ATE - media placebo) / DE placebo. Pasa con p = 1/101 y |Z| ≥ 3.
- Confusor aleatorio: columna N(0, 1) añadida al diseño; se reporta |ΔATE| por 1.000.
- Submuestreo: 50 submuestras al 80 % estratificadas por el desenlace; retención y CV.
- Control negativo: sexo del niño como desenlace (sin child_female en los controles); errores por
  conglomerado; se reporta p y el umbral de Bonferroni.
- Valor E: RR por g-computación del LPM; IC por bootstrap de conglomerados estratificado por país
  (B = 200); E puntual y E del límite del IC más cercano al nulo (VanderWeele y Ding, 2017).
- RV de Cinelli y Hazlett (2020): RV_{q=1} y RV_{q=1, α=0,05} con la fórmula cerrada a partir de t y gl.
Semilla 42 en todos los generadores (``numpy.random.default_rng``), como el cuaderno 07.
"""

from __future__ import annotations

from typing import Dict

import numpy as np
import pandas as pd
import patsy

from .especificaciones import Especificacion
from .wls import ajustar

SEMILLA = 42


def _diseno(sub: pd.DataFrame, esp: Especificacion, desenlace: str | None = None):
    y, X = patsy.dmatrices(esp.formula(desenlace), sub, return_type="dataframe")
    return y.values.ravel().astype(float), X, X.columns.get_loc(esp.tratamiento)


def _wls_coef(X: np.ndarray, y: np.ndarray, w: np.ndarray) -> np.ndarray:
    sw = np.sqrt(w)
    return np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]


def placebo(sub: pd.DataFrame, esp: Especificacion, n_rep: int = 100, semilla: int = SEMILLA) -> Dict:
    y, Xdf, j = _diseno(sub, esp)
    X = Xdf.values.astype(float)
    w = sub[esp.peso].values.astype(float)
    ate = _wls_coef(X, y, w)[j]
    rng = np.random.default_rng(semilla)
    t_raw = X[:, j].copy()
    plac = []
    for _ in range(n_rep):
        Xp = X.copy()
        Xp[:, j] = rng.permutation(t_raw)
        plac.append(_wls_coef(Xp, y, w)[j])
    plac = np.array(plac)
    b = int(np.sum(np.abs(plac) >= abs(ate)))
    z = float((ate - plac.mean()) / (plac.std() + 1e-12))
    p = (b + 1) / (n_rep + 1)
    return {"placebo_media_permil": float(plac.mean() * 1000), "placebo_de_permil": float(plac.std() * 1000),
            "placebo_p": p, "placebo_z": z,
            "placebo_supera": bool(p <= 1 / (n_rep + 1) + 1e-12 and abs(z) >= 3.0)}


def confusor_aleatorio(sub: pd.DataFrame, esp: Especificacion, semilla: int = SEMILLA) -> Dict:
    y, Xdf, j = _diseno(sub, esp)
    X = Xdf.values.astype(float)
    w = sub[esp.peso].values.astype(float)
    ate = _wls_coef(X, y, w)[j]
    ruido = np.random.default_rng(semilla).standard_normal(size=(len(y), 1))
    ate_r = _wls_coef(np.column_stack([X, ruido]), y, w)[j]
    return {"confusor_delta_permil": float(abs(ate_r - ate) * 1000), "confusor_tolerancia_permil": 0.07,
            "confusor_supera": bool(abs(ate_r - ate) * 1000 <= 0.07)}


def submuestreo(sub: pd.DataFrame, esp: Especificacion, k: int = 50, frac: float = 0.80,
                semilla: int = SEMILLA) -> Dict:
    y, Xdf, j = _diseno(sub, esp)
    X = Xdf.values.astype(float)
    w = sub[esp.peso].values.astype(float)
    ate = _wls_coef(X, y, w)[j]
    rng = np.random.default_rng(semilla)
    vivos, muertos = np.where(y == 0)[0], np.where(y == 1)[0]
    nv, nm = int(frac * len(vivos)), int(frac * len(muertos))
    ates = []
    for _ in range(k):
        idx = np.concatenate([rng.choice(vivos, nv, replace=False), rng.choice(muertos, nm, replace=False)])
        ates.append(_wls_coef(X[idx], y[idx], w[idx])[j])
    ates = np.array(ates) * 1000
    ret = float(ates.mean() / (ate * 1000) * 100)
    cv = float(ates.std() / abs(ates.mean()) * 100)
    return {"submuestreo_retencion_pct": ret, "submuestreo_cv_pct": cv,
            "submuestreo_p2_5": float(np.percentile(ates, 2.5)), "submuestreo_p97_5": float(np.percentile(ates, 97.5)),
            "submuestreo_supera": bool(80 <= ret <= 120 and cv < 25)}


def control_negativo(sub: pd.DataFrame, esp: Especificacion, n_pruebas: int = 3) -> Dict:
    ctrl = [c for c in esp.controles if c != "child_female"]
    esp_neg = Especificacion(esp.tratamiento, ctrl, esp.poblacion, esp.cluster, esp.ajuste,
                             desenlace="child_female")
    m = ajustar(sub, esp_neg)
    t = esp.tratamiento
    alfa = 0.05 / n_pruebas
    return {"neg_beta_pp": float(m.params[t] * 100), "neg_ee_pp": float(m.bse[t] * 100),
            "neg_p": float(m.pvalues[t]), "neg_alfa_bonferroni": alfa,
            "neg_supera": bool(m.pvalues[t] >= alfa)}


def _e_valor(rr: float) -> float:
    if 0 < rr < 1:
        rr = 1.0 / rr
    if rr <= 1:
        return 1.0
    return float(rr + np.sqrt(rr * (rr - 1.0)))


def rv_cinelli_hazlett(t_stat: float, gl: float, q: float = 1.0, t_crit: float = 1.96):
    """RV_q y RV_{q,α} (Cinelli y Hazlett, 2020, ecuaciones 18 y 21), en porcentaje."""
    f = q * abs(t_stat) / np.sqrt(gl)
    rv = 0.5 * (np.sqrt(f ** 4 + 4 * f ** 2) - f ** 2)
    fa = q * abs(t_stat) / np.sqrt(gl) - t_crit / np.sqrt(gl - 1)
    if fa <= 0:
        rva = 0.0
    else:
        rva = 0.5 * (np.sqrt(fa ** 4 + 4 * fa ** 2) - fa ** 2)
    return float(rv * 100), float(rva * 100)


def e_valores(sub: pd.DataFrame, esp: Especificacion, modelo, n_boot: int = 200, semilla: int = SEMILLA) -> Dict:
    t = esp.tratamiento
    w = sub[esp.peso].values.astype(float)
    p1 = float(np.average(modelo.predict(sub.assign(**{t: 1})), weights=w))
    p0 = float(np.average(modelo.predict(sub.assign(**{t: 0})), weights=w))
    rr = p1 / p0
    y, Xdf, j = _diseno(sub, esp)
    X = Xdf.values.astype(float)
    X1, X0 = X.copy(), X.copy()
    X1[:, j], X0[:, j] = 1.0, 0.0
    rng = np.random.default_rng(semilla)
    por_pais = {c: sub.loc[sub["country_code"] == c, esp.cluster].unique() for c in sub["country_code"].unique()}
    idx_cl = sub.reset_index(drop=True).groupby(esp.cluster).indices
    rrs = []
    for _ in range(n_boot):
        elegidos = np.concatenate([rng.choice(v, size=len(v), replace=True) for v in por_pais.values()])
        bi = np.concatenate([idx_cl[c] for c in elegidos])
        beta = _wls_coef(X[bi], y[bi], w[bi])
        q1 = np.average(X1[bi] @ beta, weights=w[bi])
        q0 = np.average(X0[bi] @ beta, weights=w[bi])
        if q0 > 0 and q1 > 0:
            rrs.append(q1 / q0)
    lo, hi = np.percentile(rrs, [2.5, 97.5])
    if rr < 1:
        e_ic = _e_valor(hi) if hi < 1 else 1.0
    else:
        e_ic = _e_valor(lo) if lo > 1 else 1.0
    rv, rva = rv_cinelli_hazlett(float(modelo.tvalues[t]), float(modelo.df_resid))
    return {"p1_permil": p1 * 1000, "p0_permil": p0 * 1000, "rr": rr, "rr_ic_inf": float(lo), "rr_ic_sup": float(hi),
            "e_valor": _e_valor(rr), "e_valor_ic": e_ic, "rv_pct": rv, "rv_alfa_pct": rva}


def _ols_pesada(X: np.ndarray, y: np.ndarray, w: np.ndarray):
    """WLS clásico (no robusto): coeficientes, EE y t, como los usa Cinelli y Hazlett."""
    sw = np.sqrt(w)
    Xw, yw = X * sw[:, None], y * sw
    beta, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    resid = yw - Xw @ beta
    rango = np.linalg.matrix_rank(Xw)
    gl = len(y) - rango
    sigma2 = resid @ resid / gl
    cov = sigma2 * np.linalg.pinv(Xw.T @ Xw)
    se = np.sqrt(np.diag(cov))
    return beta, se, beta / se, gl


def benchmark_cinelli_hazlett(sub: pd.DataFrame, esp: Especificacion, columna_ref: str,
                              ks=(1, 2, 3)) -> list:
    """Cotas de Cinelli y Hazlett (2020, sección 6; ``sensemakr::ovb_bounds``) para un confusor
    ``k`` veces tan fuerte como la covariable observada de referencia (columna del diseño patsy).

    Devuelve, por k: R²_{D~Z|X}, R²_{Y~Z|D,X}, el efecto ajustado (vidas por 1.000), su IC 95 %
    y si el confusor anularía el efecto o su significancia. Usa estadísticos t clásicos (no
    agrupados), como la definición original del RV.
    """
    y, Xdf, j = _diseno(sub, esp)
    X = Xdf.values.astype(float)
    w = sub[esp.peso].values.astype(float)
    r = Xdf.columns.get_loc(columna_ref)
    beta, se, tv, gl = _ols_pesada(X, y, w)
    est, se_d = beta[j], se[j]
    r2_y_xj = tv[r] ** 2 / (tv[r] ** 2 + gl)                       # R²_{Y~Xj|D,X-j}
    Xd = np.delete(X, j, axis=1)
    rd = r if r < j else r - 1
    _, _, td, gld = _ols_pesada(Xd, X[:, j], w)
    r2_d_xj = td[rd] ** 2 / (td[rd] ** 2 + gld)                    # R²_{D~Xj|X-j}
    t_d = est / se_d
    rv_q, rv_a = rv_cinelli_hazlett(t_d, gl)
    filas = []
    for k in ks:
        r2dz = k * r2_d_xj / (1 - r2_d_xj)
        if r2dz >= 1:
            filas.append({"k": k, "factible": False})
            continue
        r2zxj = k * r2_d_xj ** 2 / ((1 - k * r2_d_xj) * (1 - r2_d_xj))
        r2yz = ((np.sqrt(k) + np.sqrt(r2zxj)) / np.sqrt(1 - r2zxj)) ** 2 * (r2_y_xj / (1 - r2_y_xj))
        r2yz = min(r2yz, 1.0)
        sesgo = se_d * np.sqrt(gl) * np.sqrt(r2yz * r2dz / (1 - r2dz))
        est_aj = np.sign(est) * (abs(est) - sesgo)
        se_aj = se_d * np.sqrt((1 - r2yz) / (1 - r2dz)) * np.sqrt(gl / (gl - 1))
        lo, hi = est_aj - 1.96 * se_aj, est_aj + 1.96 * se_aj
        filas.append({"k": k, "factible": True, "r2_d_z_pct": r2dz * 100, "r2_y_z_pct": r2yz * 100,
                      "vidas_ajustadas": -est_aj * 1000, "ic95_vidas_inf": -hi * 1000, "ic95_vidas_sup": -lo * 1000,
                      "anula_efecto": bool(np.sign(est_aj) != np.sign(est) or est_aj == 0),
                      # B21: pierde la significancia del signo original si el extremo cercano al nulo
                      # lo alcanza o lo cruza (antes, un IC que cruzaba entero al signo opuesto daba False)
                      "anula_significancia": bool(hi >= 0.0) if est < 0 else bool(lo <= 0.0)})
    base = {"referencia": columna_ref, "r2_d_xj_pct": r2_d_xj * 100, "r2_y_xj_pct": r2_y_xj * 100,
            "rv_clasico_pct": rv_q, "rv_alfa_clasico_pct": rv_a, "vidas": -est * 1000}
    return [{**base, **f} for f in filas]


def bateria(sub: pd.DataFrame, esp: Especificacion, modelo, n_pruebas_neg: int = 3) -> Dict:
    out = {}
    out.update(placebo(sub, esp))
    out.update(confusor_aleatorio(sub, esp))
    out.update(submuestreo(sub, esp))
    out.update(control_negativo(sub, esp, n_pruebas_neg))
    out.update(e_valores(sub, esp, modelo))
    return out
