"""
Banco semisintético con efecto conocido (B14, punto 11).

Se conservan las covariables reales de la megacohorte (en memoria; nada se guarda) y se simulan el
tratamiento y el desenlace:

- Confusores Z (observados): educación materna, residencia urbana, índice de bienes (estandarizado),
  orden de nacimiento (estandarizado), edad de la madre (estandarizada), residencia en la infancia
  (campo) y país.
- Tratamiento: logit P(T = 1 | Z) = a0 + a·Z (escenarios «observada» y «no observada»);
  T ~ Bernoulli(0,40) independiente de Z en el escenario «sin confusión».
- Desenlace: logit P(Y = 1 | T, Z) = b0 + b·Z + τ·T. τ se calibra por bisección para que el efecto
  promedio verdadero en la población, E[p(1, Z) − p(0, Z)] ponderado, sea exactamente −20 por 1.000.
- Escenarios: (1) sin confusión, (2) confusión observada (el estimador ajusta por todo Z),
  (3) confusión no observada (mismo proceso que 2, pero el estimador omite la educación).

Estimadores: WLS (LPM con errores por conglomerado), Multi-Head TARNet con un solo cabezal (misma
arquitectura y entrenamiento que el cuaderno 05; partición agrupada de B10) y el CEVAE de B13.
Intervalos: WLS, IC 95 % agrupado; TARNet, bootstrap por conglomerado sobre los CATE fijos (B = 100,
como el cuaderno 05); CEVAE, bootstrap por conglomerado sobre los ITE fijos (B = 100). Los dos
últimos no reentrenan y no capturan la variabilidad del entrenamiento.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import statsmodels.api as sm
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

from .cevae import entrenar_cevae_matriz
from .tarnet import MultiHeadTARNet

EFECTO_VERDADERO = -0.020
PAISES = ["BO", "BR", "CO", "DR", "GU", "PE"]
COEF_T = {"edu": 1.5, "urban": 0.6, "assets": 0.4, "bord": -0.3, "age": 0.1, "campo": -0.4}
COEF_Y = {"edu": -1.1, "urban": -0.2, "assets": -0.2, "bord": 0.25, "age": -0.05, "campo": 0.3}
EFECTO_PAIS_T = {"BO": 0.0, "BR": 0.3, "CO": 0.4, "DR": 0.2, "GU": -0.4, "PE": 0.0}
EFECTO_PAIS_Y = {"BO": 0.3, "BR": -0.1, "CO": -0.4, "DR": -0.1, "GU": 0.1, "PE": 0.2}


def confusores(df: pd.DataFrame) -> pd.DataFrame:
    z = pd.DataFrame(index=df.index)
    z["edu"] = df["treatment_maternal_edu"].astype(float)
    z["urban"] = df["urban_residence"].astype(float)
    for c, col in (("assets", "household_assets_score"), ("bord", "birth_order"), ("age", "mother_age")):
        v = df[col].astype(float)
        z[c] = (v - v.mean()) / v.std()
    z["campo"] = (df["childhood_residence"].fillna(df["childhood_residence"].median()) == 3).astype(float)
    for p in PAISES[1:]:
        z[f"pais_{p}"] = (df["country_code"] == p).astype(float)
    return z


def _lineal(z, coef, pais_coef, df):
    lin = sum(coef[k] * z[k].values for k in coef)
    return lin + df["country_code"].map(pais_coef).values


def _sig(x):
    return 1.0 / (1.0 + np.exp(-x))


NO_LINEAL = {"edu_x_urban_T": 0.8, "edad2_T": 0.3, "edu_x_urban_Y": -0.5, "edad2_Y": 0.25, "heterogeneidad_edu": -0.6}
"""Escenario 4 (ajuste de B14): interacción educación × urbano y edad cuadrática en T y en Y, y efecto
heterogéneo según la educación: término del tratamiento en logit = τ·(1 − 0,6·educación)."""


def simular(df: pd.DataFrame, escenario: str, semilla: int) -> dict:
    """``escenario``: "sin_confusion", "confusion" (escenarios 2 y 3) o "no_lineal" (escenario 4)."""
    rng = np.random.default_rng(semilla)
    z = confusores(df)
    w = df["sample_weight"].values
    nl = escenario == "no_lineal"
    extra_t = (NO_LINEAL["edu_x_urban_T"] * z["edu"].values * z["urban"].values
               + NO_LINEAL["edad2_T"] * z["age"].values ** 2) if nl else 0.0
    extra_y = (NO_LINEAL["edu_x_urban_Y"] * z["edu"].values * z["urban"].values
               + NO_LINEAL["edad2_Y"] * z["age"].values ** 2) if nl else 0.0
    mult = (1.0 + NO_LINEAL["heterogeneidad_edu"] * z["edu"].values) if nl else 1.0
    if escenario == "sin_confusion":
        pt = np.full(len(df), 0.40)
    else:
        lin_t = _lineal(z, COEF_T, EFECTO_PAIS_T, df) + extra_t
        a0 = _calibrar_intercepto(lin_t, w, 0.40)
        pt = _sig(a0 + lin_t)
    t = rng.binomial(1, pt)
    lin_y = _lineal(z, COEF_Y, EFECTO_PAIS_Y, df) + extra_y
    b0 = _calibrar_intercepto(lin_y, w, 0.075)
    tau = _calibrar_tau(b0 + lin_y, w, EFECTO_VERDADERO, mult)
    p1, p0 = _sig(b0 + lin_y + tau * mult), _sig(b0 + lin_y)
    y = rng.binomial(1, np.where(t == 1, p1, p0))
    return {"t": t, "y": y, "z": z, "tau_logit": tau, "efecto_verdadero": float(np.average(p1 - p0, weights=w)),
            "efecto_verdadero_sin_pesos": float(np.mean(p1 - p0)),
            "cobertura_t": float(np.average(t, weights=w)), "mortalidad": float(np.average(y, weights=w))}


def _calibrar_intercepto(lin, w, objetivo):
    lo, hi = -10.0, 10.0
    for _ in range(80):
        m = (lo + hi) / 2
        if np.average(_sig(m + lin), weights=w) < objetivo:
            lo = m
        else:
            hi = m
    return (lo + hi) / 2


def _calibrar_tau(eta, w, objetivo, mult=1.0):
    lo, hi = -5.0, 0.0
    for _ in range(80):
        m = (lo + hi) / 2
        if np.average(_sig(eta + m * mult) - _sig(eta), weights=w) < objetivo:
            lo = m
        else:
            hi = m
    return (lo + hi) / 2


def columnas_ajuste(z: pd.DataFrame, omitir_educacion: bool):
    return [c for c in z.columns if not (omitir_educacion and c == "edu")]


def est_wls(z, t, y, w, grupos, cols):
    X = sm.add_constant(np.column_stack([t, z[cols].values]))
    m = sm.WLS(y, X, weights=w).fit(cov_type="cluster", cov_kwds={"groups": grupos})
    lo, hi = m.conf_int()[1]
    return float(m.params[1]), float(lo), float(hi)


def _boot_media(v, w, grupos, n_boot=100, semilla=42):
    cod, inv = np.unique(grupos, return_inverse=True)
    rng = np.random.RandomState(semilla)
    est = []
    for _ in range(n_boot):
        mult = np.bincount(rng.choice(len(cod), size=len(cod), replace=True), minlength=len(cod))[inv]
        est.append(np.sum(v * w * mult) / np.sum(w * mult))
    return float(np.percentile(est, 2.5)), float(np.percentile(est, 97.5))


def est_tarnet(z, t, y, w, grupos, cols, semilla=42, num_hilos=None):
    """Multi-Head TARNet con un solo cabezal (K = 1): misma arquitectura y entrenamiento que el
    cuaderno 05, partición agrupada por conglomerado (B10)."""
    if num_hilos:
        torch.set_num_threads(num_hilos)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    X = z[cols].values.astype(np.float64)
    itr, iva = next(GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=semilla).split(X, groups=grupos))
    mu, sd = X[itr].mean(0), X[itr].std(0) + 1e-8
    Xs = torch.tensor((X - mu) / sd, dtype=torch.float32)
    T = torch.tensor(t.reshape(-1, 1), dtype=torch.float32)
    M = torch.ones_like(T)
    Y = torch.tensor(y.reshape(-1, 1), dtype=torch.float32)
    W = torch.tensor(w.reshape(-1, 1), dtype=torch.float32)
    tl = DataLoader(TensorDataset(Xs[itr], T[itr], M[itr], Y[itr], W[itr]), batch_size=256, shuffle=True)
    vl = DataLoader(TensorDataset(Xs[iva], T[iva], M[iva], Y[iva], W[iva]), batch_size=512)
    torch.manual_seed(semilla)
    net = MultiHeadTARNet(in_features=X.shape[1], num_treatments=1)
    opt = optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)
    bce = nn.BCELoss(reduction="none")
    mejor, estado, pac = float("inf"), None, 0
    for _ in range(35):
        net.train()
        for xb, tb, mb, yb, wb in tl:
            opt.zero_grad()
            ((bce(net(xb, tb, mb), yb) * wb).sum() / wb.sum()).backward()
            opt.step()
        net.eval()
        va = vw = 0.0
        with torch.no_grad():
            for xb, tb, mb, yb, wb in vl:
                va += (bce(net(xb, tb, mb), yb) * wb).sum().item()
                vw += wb.sum().item()
        vloss = va / vw
        sch.step(vloss)
        if vloss < mejor:
            mejor, estado, pac = vloss, {k: v.clone() for k, v in net.state_dict().items()}, 0
        else:
            pac += 1
        if pac >= 7:
            break
    net.load_state_dict(estado)
    marg, _ = net.cates(Xs, T)
    cate = marg[:, 0]
    lo, hi = _boot_media(cate, w, grupos)
    return float(np.average(cate, weights=w)), lo, hi


def est_cevae(z, t, y, w, grupos, cols, semilla=42, num_hilos=None):
    zz = z[cols]
    cont = [c for c in zz.columns if not set(np.unique(zz[c].values)).issubset({0.0, 1.0})]
    binr = [c for c in zz.columns if c not in cont]
    r = entrenar_cevae_matriz(zz[cont + binr].values, len(cont), t, y, w, grupos, semilla, num_hilos=num_hilos)
    ite = r["_ite"]
    lo, hi = _boot_media(ite, w, grupos)
    return float(np.average(ite, weights=w)), lo, hi
