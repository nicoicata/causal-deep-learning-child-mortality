"""
Bootstrap por conglomerado conjunto para comparar intervenciones (B4, punto 9).

Todas las intervenciones se reestiman sobre **los mismos remuestreos** de conglomerados, de modo que
las diferencias entre ellas conservan su correlación (comparten nacimientos y conglomerados).

Cada réplica sortea conglomerados ``country_cluster`` con reemplazo (mismo generador y número de
réplicas que el bootstrap vigente del cuaderno 05: ``np.random.seed(42)``, B = 100) y se traduce en
una multiplicidad por fila; el WLS de la réplica usa peso = sample_weight × multiplicidad, que es
equivalente a duplicar las filas sorteadas.
"""

from __future__ import annotations

from itertools import combinations
from typing import Dict, List

import numpy as np
import pandas as pd
import patsy

from .especificaciones import especificacion
from .wls import poblacion


def _wls(X, y, w):
    sw = np.sqrt(w)
    return np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]


def bootstrap_conjunto(df: pd.DataFrame, tratamientos: List[str], ajuste: str = "victora",
                       n_boot: int = 100, semilla: int = 42, cluster: str = "country_cluster") -> Dict:
    df = df.reset_index(drop=True)
    disenos = {}
    for t in tratamientos:
        esp = especificacion(t, ajuste)
        sub = poblacion(df, esp)
        y, X = patsy.dmatrices(esp.formula(), sub, return_type="dataframe")
        disenos[t] = (sub.index.values, X.values.astype(float), y.values.ravel().astype(float),
                      sub[esp.peso].values.astype(float), X.columns.get_loc(t))
    puntual = {t: -_wls(X, y, w)[j] * 1000 for t, (_, X, y, w, j) in disenos.items()}

    codigos, grupos = np.unique(df[cluster].values, return_inverse=True)
    n_cl = len(codigos)
    rng = np.random.RandomState(semilla)
    reps = np.empty((n_boot, len(tratamientos)))
    for b in range(n_boot):
        elegidos = rng.choice(n_cl, size=n_cl, replace=True)
        mult_cl = np.bincount(elegidos, minlength=n_cl)
        mult = mult_cl[grupos].astype(float)
        for k, t in enumerate(tratamientos):
            filas, X, y, w, j = disenos[t]
            m = mult[filas]
            keep = m > 0
            reps[b, k] = -_wls(X[keep], y[keep], (w * m)[keep])[j] * 1000
    return {"puntual": puntual, "replicas": pd.DataFrame(reps, columns=tratamientos), "n_conglomerados": n_cl}


def diferencias_por_pares(res: Dict) -> pd.DataFrame:
    reps, pt = res["replicas"], res["puntual"]
    filas = []
    for a, b in combinations(reps.columns, 2):
        d = reps[a] - reps[b]
        dp = pt[a] - pt[b]
        lo, hi = np.percentile(d, [2.5, 97.5])
        se = float(d.std(ddof=1))
        p_boot = float(min(1.0, 2 * min((d <= 0).mean(), (d >= 0).mean())))
        from scipy import stats
        p_norm = float(2 * stats.norm.sf(abs(dp) / se)) if se > 0 else 0.0
        filas.append({"a": a, "b": b, "diferencia_vidas": dp, "ee_boot": se, "ic95_inf": lo, "ic95_sup": hi,
                      "p_boot": p_boot, "p_normal": p_norm, "significativa_ic95": bool(lo > 0 or hi < 0)})
    out = pd.DataFrame(filas)
    # Holm sobre las comparaciones (sensibilidad por multiplicidad), con p normal
    orden = np.argsort(out["p_normal"].values)
    m = len(out)
    holm = np.empty(m)
    acum = 0.0
    for r, i in enumerate(orden):
        acum = max(acum, min(1.0, (m - r) * out["p_normal"].values[i]))
        holm[i] = acum
    out["p_holm"] = holm
    out["significativa_holm"] = out["p_holm"] < 0.05
    return out


def niveles(puntual: Dict[str, float], pares: pd.DataFrame, incluir: List[str], col_sig: str = "significativa_ic95"):
    """Ordenamiento en niveles: el nivel empieza en la intervención de mayor efecto que queda, y
    reúne a todas las que no se distinguen significativamente de ella. Se informa además si hay
    traslapes (una intervención de un nivel inferior que no se distingue de otra de un nivel superior)."""
    def sig(a, b):
        r = pares[((pares.a == a) & (pares.b == b)) | ((pares.a == b) & (pares.b == a))]
        return bool(r[col_sig].iloc[0])
    pendientes = sorted(incluir, key=lambda t: -puntual[t])
    asignado, nivel = {}, 0
    while pendientes:
        nivel += 1
        cabeza = pendientes[0]
        miembros = [t for t in pendientes if t == cabeza or not sig(cabeza, t)]
        for t in miembros:
            asignado[t] = nivel
        pendientes = [t for t in pendientes if t not in miembros]
    traslapes = []
    for a in incluir:
        for b in incluir:
            if asignado[a] < asignado[b] and not sig(a, b):
                traslapes.append((a, b))
    return asignado, traslapes
