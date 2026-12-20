"""
CEVAE estándar de un tratamiento (Louizos et al., 2017) por intervención (B13, punto 10).

Modelo generativo: z ~ N(0, I); x | z (gaussiana de varianza unitaria para las continuas
estandarizadas y Bernoulli para las binarias); t | z ~ Bernoulli; y | t, z ~ Bernoulli con dos
cabezales (t = 0 y t = 1).
Red de inferencia (como en el artículo): q(t | x), q(y | x, t) (dos cabezales) y q(z | x, t, y).
Pérdida: −ELBO + términos auxiliares −log q(t* | x) − log q(y* | x, t*), ponderada por el peso
muestral normalizado (media 1), como el CEVAE vigente.
Estimación: para cada x se muestrean t̂ ~ q(t | x), ŷ ~ q(y | x, t̂), z ~ q(z | x, t̂, ŷ) (L = 20
muestras con generador fijo) y ITE = p(y = 1 | t = 1, z) − p(y = 1 | t = 0, z); el ATE es su
media ponderada sobre la población de la intervención.

Protocolo de entrenamiento idéntico al CEVAE vigente (src/models/cevae_uncertainty.py): d_z = 20,
oculta 64, AdamW (lr 1e-3, wd 1e-4), ReduceLROnPlateau (factor 0,5, paciencia 4), máximo 150 épocas,
paciencia 15, lote 128, recorte del gradiente a 5. Cambios del Bloque B: covariables = conjunto de
ajuste de B3 de cada intervención (más indicadores de faltante, B11) y partición 70/15/15
agrupada por conglomerado único (B10).
"""

from __future__ import annotations

import copy
from typing import Dict, List

import numpy as np
import pandas as pd
import patsy
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.model_selection import GroupShuffleSplit
from torch.utils.data import DataLoader, TensorDataset

from .especificaciones import especificacion
from .wls import poblacion

FALTA_COMPONENTES_BIENES = ["has_bicycle", "has_motorcycle", "has_car", "has_tractor",
                            "watches_tv_weekly", "listens_radio_daily"]


def _mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.ELU(), nn.Linear(h, h), nn.ELU(), nn.Linear(h, o))


class CEVAEEstandar(nn.Module):
    def __init__(self, x_dim: int, cont_dim: int, z_dim: int = 20, h: int = 64):
        super().__init__()
        self.cont_dim, self.z_dim = cont_dim, z_dim
        # inferencia
        self.q_t_x = _mlp(x_dim, h, 1)
        self.q_y_xt0, self.q_y_xt1 = _mlp(x_dim, h, 1), _mlp(x_dim, h, 1)
        self.q_z = _mlp(x_dim + 2, h, 2 * z_dim)
        # generativo
        self.p_x_z = _mlp(z_dim, h, x_dim)
        self.p_t_z = _mlp(z_dim, h // 2, 1)
        self.p_y_tz0, self.p_y_tz1 = _mlp(z_dim, h // 2, 1), _mlp(z_dim, h // 2, 1)

    def encode(self, x, t, y):
        mu, logvar = self.q_z(torch.cat([x, t, y], dim=1)).chunk(2, dim=1)
        return mu, logvar.clamp(-8, 8)

    def q_y(self, x, t):
        return t * self.q_y_xt1(x) + (1 - t) * self.q_y_xt0(x)

    def perdida(self, x, t, y, w):
        mu, logvar = self.encode(x, t, y)
        z = mu + torch.randn_like(mu) * torch.exp(0.5 * logvar)
        xr = self.p_x_z(z)
        c = self.cont_dim
        lx = F.mse_loss(xr[:, :c], x[:, :c], reduction="none").sum(1, keepdim=True) * 0.5 \
            + F.binary_cross_entropy_with_logits(xr[:, c:], x[:, c:], reduction="none").sum(1, keepdim=True)
        lt = F.binary_cross_entropy_with_logits(self.p_t_z(z), t, reduction="none")
        ly_logit = t * self.p_y_tz1(z) + (1 - t) * self.p_y_tz0(z)
        ly = F.binary_cross_entropy_with_logits(ly_logit, y, reduction="none")
        kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp(), dim=1, keepdim=True)
        aux = F.binary_cross_entropy_with_logits(self.q_t_x(x), t, reduction="none") \
            + F.binary_cross_entropy_with_logits(self.q_y(x, t), y, reduction="none")
        return torch.mean(w * (lx + lt + ly + kl + aux))

    @torch.no_grad()
    def ite(self, x, L: int = 20, semilla: int = 0) -> np.ndarray:
        g = torch.Generator().manual_seed(semilla)
        acc = torch.zeros(len(x), 1)
        for _ in range(L):
            pt = torch.sigmoid(self.q_t_x(x))
            th = torch.bernoulli(pt, generator=g)
            py = torch.sigmoid(self.q_y(x, th))
            yh = torch.bernoulli(py, generator=g)
            mu, logvar = self.encode(x, th, yh)
            z = mu + torch.randn(mu.shape, generator=g) * torch.exp(0.5 * logvar)
            acc += torch.sigmoid(self.p_y_tz1(z)) - torch.sigmoid(self.p_y_tz0(z))
        return (acc / L).squeeze(1).numpy()


def matriz_covariables(df: pd.DataFrame, t: str):
    """Población y covariables (proxies) de la intervención ``t``: conjunto de ajuste de B3 (columnas
    del diseño patsy sin intercepto) + indicadores de faltante (B11) de las variables que lo tienen."""
    esp = especificacion(t, "victora")
    sub = poblacion(df, esp)
    if f"falta_{t}" in sub.columns:          # tratamiento con NaN de origen: se excluye (no se imputa 0)
        sub = sub[sub[f"falta_{t}"] == 0]
    X = patsy.dmatrix(" + ".join(esp.controles), sub, return_type="dataframe").drop(columns="Intercept")
    extra = []
    for c in esp.controles:
        if f"falta_{c}" in sub.columns:
            extra.append(f"falta_{c}")
    if "household_assets_score" in esp.controles:
        extra += [f"falta_{c}" for c in FALTA_COMPONENTES_BIENES]
    for e in dict.fromkeys(extra):
        if sub[e].nunique() > 1:
            X[e] = sub[e].astype(float).values
    binarias = [c for c in X.columns if set(np.unique(X[c].values)).issubset({0.0, 1.0})]
    continuas = [c for c in X.columns if c not in binarias]
    return sub, X[continuas + binarias], continuas, binarias, esp


def entrenar_cevae(df: pd.DataFrame, t: str, semilla: int, max_epocas: int = 150, paciencia: int = 15,
                   lote: int = 128, num_hilos: int | None = None) -> Dict:
    sub, X, cont, binr, esp = matriz_covariables(df, t)
    r = entrenar_cevae_matriz(X.values, len(cont), sub[t].values, sub["infant_mortality"].values,
                              sub["sample_weight"].values, sub["country_cluster"].values, semilla,
                              max_epocas, paciencia, lote, num_hilos)
    ate = float(np.average(r.pop("_ite"), weights=sub["sample_weight"].values))
    return {"intervencion": t, "semilla": semilla, "n": int(len(sub)), "n_covariables": int(X.shape[1]),
            "n_continuas": len(cont), **r, "ate_permil": ate * 1000, "vidas_por_1000": -ate * 1000}


def entrenar_cevae_matriz(Xv: np.ndarray, n_cont: int, t: np.ndarray, y: np.ndarray, w: np.ndarray,
                          grupos: np.ndarray, semilla: int, max_epocas: int = 150, paciencia: int = 15,
                          lote: int = 128, num_hilos: int | None = None) -> Dict:
    """Núcleo de entrenamiento sobre matrices: las primeras ``n_cont`` columnas son continuas."""
    if num_hilos:
        torch.set_num_threads(num_hilos)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    cont = list(range(n_cont))
    i_tr, i_tmp = next(GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=semilla).split(Xv, groups=grupos))
    i_va_rel, _ = next(GroupShuffleSplit(n_splits=1, test_size=0.50, random_state=semilla)
                       .split(i_tmp, groups=grupos[i_tmp]))
    i_va = i_tmp[i_va_rel]
    Xv = np.array(Xv, dtype=np.float64)
    mu_c, sd_c = Xv[i_tr, :n_cont].mean(0), Xv[i_tr, :n_cont].std(0) + 1e-8
    Xv[:, :n_cont] = (Xv[:, :n_cont] - mu_c) / sd_c
    Xt = torch.tensor(Xv, dtype=torch.float32)
    T = torch.tensor(np.asarray(t, dtype=float).reshape(-1, 1), dtype=torch.float32)
    Y = torch.tensor(np.asarray(y, dtype=float).reshape(-1, 1), dtype=torch.float32)
    W = torch.tensor(np.asarray(w, dtype=float).reshape(-1, 1), dtype=torch.float32)

    def cargador(idx, mezclar):
        ww = W[idx] / W[idx].mean()
        return DataLoader(TensorDataset(Xt[idx], T[idx], Y[idx], ww), batch_size=lote, shuffle=mezclar)

    tl, vl = cargador(i_tr, True), cargador(i_va, False)
    modelo = CEVAEEstandar(Xt.shape[1], len(cont))
    opt = optim.AdamW(modelo.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=4, min_lr=1e-5)
    mejor, mejores_pesos, mejor_ep, sin_mejora, ep = float("inf"), None, 0, 0, 0
    for ep in range(1, max_epocas + 1):
        modelo.train()
        for xb, tb, yb, wb in tl:
            opt.zero_grad()
            l = modelo.perdida(xb, tb, yb, wb)
            l.backward()
            torch.nn.utils.clip_grad_norm_(modelo.parameters(), max_norm=5.0)
            opt.step()
        modelo.eval()
        acc, n = 0.0, 0
        with torch.no_grad():
            for xb, tb, yb, wb in vl:
                acc += modelo.perdida(xb, tb, yb, wb).item() * len(xb)
                n += len(xb)
        vloss = acc / n
        sch.step(vloss)
        if vloss < mejor - 1e-4:
            mejor, mejores_pesos, mejor_ep, sin_mejora = vloss, copy.deepcopy(modelo.state_dict()), ep, 0
        else:
            sin_mejora += 1
        if sin_mejora >= paciencia:
            break
    modelo.load_state_dict(mejores_pesos)
    modelo.eval()
    ite = modelo.ite(Xt, L=20, semilla=semilla)
    return {"n_entrenamiento": int(len(i_tr)), "n_validacion": int(len(i_va)),
            "conglomerados_compartidos": int(len(set(grupos[i_tr]) & set(grupos[i_va]))),
            "mejor_epoca": mejor_ep, "epoca_parada": ep, "mejor_perdida_val": mejor,
            "_pesos": mejores_pesos, "_ite": ite}
