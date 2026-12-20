"""
Multi-Head TARNet configurable (B8-B12).

Con todas las opciones desactivadas reproduce exactamente el cuaderno 05 (celdas 8, 11, 14 y 17):
mismas 23 covariables, partición, arquitectura, optimizador, parada temprana y consumo del
generador aleatorio (B1: 58,65 / 0,24116 / 0,6783 con la semilla 42).

Opciones (cada corrección activa la suya):
- ``pais`` (B8): el país entra a la red con la misma codificación del WLS (efectos fijos de país),
  como 6 columnas one-hot.
- ``mascara_primogenitos`` (B9): los primogénitos no entrenan el cabezal de espaciamiento
  (máscara M = 0), en lugar de entrar como tratados (T = 1).
- ``particion="conglomerado"`` (B10): partición entrenamiento/validación 80/20 agrupada por el
  conglomerado único país_v001 (todos los nacimientos de un conglomerado caen del mismo lado).
- ``indicadores_faltantes`` (B11): cada covariable cuyo NaN de origen se convertía en 0 recibe su
  indicador de faltante; los tratamientos con NaN de origen (agua, inodoro, educación,
  alfabetización) pasan a NaN y la máscara los excluye de su cabezal. Desde B20, con esta opción la
  educación de la pareja usa ``partner_edu_secondary_v2`` (el «no sabe» de v701 deja de contar como
  secundaria y se marca en su indicador de faltante).
- ``sin_post_desenlace`` (B21): quita de las entradas ``mother_currently_working`` (v714), que se mide
  en la entrevista, 12-59 meses después del nacimiento, y puede responder a la muerte del niño (fuga del
  desenlace; colisionador T -> v714 <- Y). Tampoco entra su indicador de faltante. El WLS de Victora y
  el CEVAE ya no la usaban.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset

TRATAMIENTOS_RED = ["optimal_birth_spacing", "toilet_flush", "delivery_skilled", "maternal_literacy",
                    "tetanus_prenatal", "water_piped", "prenatal_skilled", "treatment_maternal_edu"]

COVARIABLES_23 = ["birth_order", "child_female", "childhood_residence", "has_bicycle", "has_car",
                  "has_motorcycle", "has_tractor", "household_assets_score", "is_twin", "listens_radio_daily",
                  "mother_age", "mother_age_first_birth", "mother_birth_year", "mother_currently_working",
                  "mother_teen_pregnancy", "partner_agricultural", "partner_edu_secondary",
                  "previous_child_deaths", "region_altiplano", "region_llanos", "region_valle",
                  "urban_residence", "watches_tv_weekly"]
"""Las p = 23 covariables del cuaderno 05 (celda 8), en su orden alfabético."""

PAISES = ["BO", "BR", "CO", "DR", "GU", "PE"]
COV_CON_FALTANTE = ["has_bicycle", "has_motorcycle", "has_car", "has_tractor", "watches_tv_weekly",
                    "listens_radio_daily", "partner_edu_secondary", "partner_agricultural",
                    "mother_currently_working"]
TRAT_CON_FALTANTE = ["water_piped", "toilet_flush", "treatment_maternal_edu", "maternal_literacy"]
POST_DESENLACE = ["mother_currently_working"]
"""Covariables medidas en la entrevista que pueden responder a la muerte del niño (B21)."""


@dataclass
class OpcionesRed:
    pais: bool = False
    mascara_primogenitos: bool = False
    particion: str = "aleatoria"          # "aleatoria" | "conglomerado"
    indicadores_faltantes: bool = False
    sin_post_desenlace: bool = False

    def etiqueta(self) -> str:
        partes = [n for n, v in (("pais", self.pais), ("mascara", self.mascara_primogenitos),
                                 ("conglomerado", self.particion == "conglomerado"),
                                 ("faltantes", self.indicadores_faltantes),
                                 ("sin_v714", self.sin_post_desenlace)) if v]
        return "+".join(partes) or "original"


class MultiHeadTARNet(nn.Module):
    """Arquitectura idéntica a la del cuaderno 05 (celda 11)."""

    def __init__(self, in_features=23, num_treatments=8, hidden_dim=128, rep_dim=64, head_dim=32, dropout_rate=0.20):
        super().__init__()
        self.num_treatments = num_treatments
        self.shared_trunk = nn.Sequential(
            nn.Linear(in_features, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ELU(), nn.Dropout(dropout_rate),
            nn.Linear(hidden_dim, rep_dim), nn.BatchNorm1d(rep_dim), nn.ELU(), nn.Dropout(dropout_rate / 2.0))
        self.baseline_head = nn.Sequential(nn.Linear(rep_dim, head_dim), nn.ELU(), nn.Linear(head_dim, 1))
        self.treatment_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(rep_dim, head_dim), nn.ELU(), nn.Linear(head_dim, 1)) for _ in range(num_treatments)])

    def forward(self, x, t, m=None):
        phi = self.shared_trunk(x)
        base = self.baseline_head(phi)
        shift = torch.zeros_like(base)
        for k in range(self.num_treatments):
            h = self.treatment_heads[k](phi)
            shift = shift + ((m[:, k:k + 1] * t[:, k:k + 1] * h) if m is not None else (t[:, k:k + 1] * h))
        return torch.sigmoid(base + shift)

    def cates(self, x, t, m=None):
        """CATE marginal (CDE puntual, T_{-k} observados con máscara m_{ij}, Ec. 3.10) y aislado (T_{-k} = 0)."""
        self.eval()
        with torch.no_grad():
            phi = self.shared_trunk(x)
            base = self.baseline_head(phi)
            ho = [self.treatment_heads[k](phi) for k in range(self.num_treatments)]
            tm_eff = (t * m) if m is not None else t
            tot = sum(tm_eff[:, k:k + 1] * ho[k] for k in range(self.num_treatments))
            marg, iso = [], []
            for k in range(self.num_treatments):
                no_k = base + tot - tm_eff[:, k:k + 1] * ho[k]
                marg.append((torch.sigmoid(no_k + ho[k]) - torch.sigmoid(no_k)).squeeze(1).numpy())
                iso.append((torch.sigmoid(base + ho[k]) - torch.sigmoid(base)).squeeze(1).numpy())
            return np.column_stack(marg), np.column_stack(iso)


class _Datos(Dataset):
    def __init__(self, x, t, m, y, w):
        self.x = torch.tensor(x, dtype=torch.float32)
        self.t = torch.tensor(t, dtype=torch.float32)
        self.m = torch.tensor(m, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1)
        self.w = torch.tensor(w, dtype=torch.float32).unsqueeze(1)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, i):
        return self.x[i], self.t[i], self.m[i], self.y[i], self.w[i]


def preparar(df: pd.DataFrame, op: OpcionesRed) -> tuple:
    """Matriz de covariables (sin escalar), tratamientos con NaN y nombres de columnas."""
    d = df.copy()
    excluidas = set(POST_DESENLACE) if op.sin_post_desenlace else set()
    cov = [c for c in COVARIABLES_23 if c not in excluidas]
    if op.indicadores_faltantes:
        # B20: educación de la pareja sin el «no sabe» (v701 = 8) como secundaria; el 8 entra en
        # falta_partner_edu_secondary (datos.py). Se conserva el nombre de la columna de las 23.
        d["partner_edu_secondary"] = df["partner_edu_secondary_v2"].astype(float)
        for c in COV_CON_FALTANTE:
            if c in excluidas:
                continue
            d[f"falta_{c}"] = df[f"falta_{c}"].astype(float)
            cov.append(f"falta_{c}")
        d["falta_childhood_residence"] = df["childhood_residence"].isna().astype(float)
        cov.append("falta_childhood_residence")
        for t in TRAT_CON_FALTANTE:
            d[t] = df[t].where(df[f"falta_{t}"] == 0, np.nan)
    if op.pais:
        for p in PAISES:
            d[f"pais_{p}"] = (df["country_code"] == p).astype(float)
            cov.append(f"pais_{p}")
    return d, cov


def entrenar(df: pd.DataFrame, op: OpcionesRed, semilla: int = 42, max_epocas: int = 35, paciencia: int = 7,
             ruta_pesos: Optional[Path] = None, num_hilos: Optional[int] = None,
             covariables_extra: Optional[list] = None) -> Dict:
    """``covariables_extra`` (B12, refutación C4): columnas de ``df`` que se agregan a la entrada,
    por ejemplo un confusor aleatorio N(0, 1)."""
    if num_hilos:
        torch.set_num_threads(num_hilos)
    np.random.seed(semilla)
    torch.manual_seed(semilla)
    d, cov = preparar(df, op)
    cov = cov + list(covariables_extra or [])

    if op.particion == "conglomerado":
        gss = GroupShuffleSplit(n_splits=1, test_size=0.20, random_state=semilla)
        itr, iva = next(gss.split(d, groups=d["country_cluster"].values))
        train_df, val_df = d.iloc[itr].copy(), d.iloc[iva].copy()
    else:
        strat = d["country_code"].astype(str) + "_" + d["infant_mortality"].astype(str)
        train_df, val_df = train_test_split(d, test_size=0.20, random_state=semilla, stratify=strat)

    moda = float(train_df["childhood_residence"].mode()[0])
    for x in (train_df, val_df, d):
        x["childhood_residence"] = x["childhood_residence"].fillna(moda)
    scaler = StandardScaler()
    Xtr = scaler.fit_transform(train_df[cov].values)
    Xva = scaler.transform(val_df[cov].values)

    def tm(x):
        raw = x[TRATAMIENTOS_RED].values.astype(float)
        m = (~np.isnan(raw)).astype(np.float32)
        if op.mascara_primogenitos:
            m[(x["is_firstborn"] == 1).values, TRATAMIENTOS_RED.index("optimal_birth_spacing")] = 0.0
        return m, np.nan_to_num(raw, nan=0.0).astype(np.float32)

    Mtr, Ttr = tm(train_df)
    Mva, Tva = tm(val_df)
    # BatchNorm no admite un lote de 1 fila al entrenar: solo si el último lote quedaría con 1 fila se
    # descarta (no ocurre en la corrida vigente: 15.792 = 61×256 + 176; sí en algunas submuestras de B12).
    tl = DataLoader(_Datos(Xtr, Ttr, Mtr, train_df["infant_mortality"].values.astype(np.float32),
                           train_df["sample_weight"].values.astype(np.float32)), batch_size=256, shuffle=True,
                    drop_last=(len(train_df) % 256 == 1))
    vl = DataLoader(_Datos(Xva, Tva, Mva, val_df["infant_mortality"].values.astype(np.float32),
                           val_df["sample_weight"].values.astype(np.float32)), batch_size=512, shuffle=False)

    torch.manual_seed(semilla)
    net = MultiHeadTARNet(in_features=len(cov), num_treatments=len(TRATAMIENTOS_RED))
    _ = next(iter(tl))  # mismo consumo del generador que la prueba de forward del cuaderno 05 (celda 11)
    opt = optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    sch = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)
    bce = nn.BCELoss(reduction="none")
    ruta = ruta_pesos or Path(tempfile.gettempdir()) / f"tarnet_{op.etiqueta()}_{semilla}.pt"
    mejor, mejor_ep, mejor_auc, pac, hist = float("inf"), 0, 0.0, 0, []
    for ep in range(1, max_epocas + 1):
        net.train()
        for xb, tb, mb, yb, wb in tl:
            opt.zero_grad()
            ((bce(net(xb, tb, mb), yb) * wb).sum() / wb.sum()).backward()
            opt.step()
        net.eval()
        va, vw, yt, yp = 0.0, 0.0, [], []
        with torch.no_grad():
            for xb, tb, mb, yb, wb in vl:
                yh = net(xb, tb, mb)
                va += (bce(yh, yb) * wb).sum().item()
                vw += wb.sum().item()
                yt.append(yb.numpy()); yp.append(yh.numpy())
        vloss = va / vw
        sch.step(vloss)
        auc = roc_auc_score(np.concatenate(yt).ravel(), np.concatenate(yp).ravel())
        hist.append((ep, vloss, auc))
        if vloss < mejor:
            mejor, mejor_ep, mejor_auc, pac = vloss, ep, auc, 0
            ruta.parent.mkdir(parents=True, exist_ok=True)
            torch.save(net.state_dict(), ruta)
        else:
            pac += 1
        if pac >= paciencia:
            break
    net.load_state_dict(torch.load(ruta, weights_only=True))

    X = torch.tensor(scaler.transform(d[cov].values), dtype=torch.float32)
    Mall, Tall = tm(d)
    marg, iso = net.cates(X, torch.tensor(Tall), torch.tensor(Mall))
    for k, t in enumerate(TRATAMIENTOS_RED):
        nanm = d[t].isna().values
        marg[nanm, k] = np.nan
        iso[nanm, k] = np.nan
    iso[(d["is_firstborn"] == 1).values, TRATAMIENTOS_RED.index("optimal_birth_spacing")] = np.nan
    w = d["sample_weight"].values
    efectos = {}
    for k, t in enumerate(TRATAMIENTOS_RED):
        msk = _mascara_poblacion(d, t)
        mm = msk & ~np.isnan(marg[:, k])
        mi = msk & ~np.isnan(iso[:, k])
        efectos[t] = {"cde_vidas": -float(np.average(marg[mm, k], weights=w[mm])) * 1000,
                      "aislado_vidas": -float(np.average(iso[mi, k], weights=w[mi])) * 1000}
    return {"opciones": asdict(op), "etiqueta": op.etiqueta(), "semilla": semilla, "n_covariables": len(cov),
            "n_entrenamiento": len(train_df), "n_validacion": len(val_df),
            "conglomerados_compartidos": int(len(set(train_df["country_cluster"]) & set(val_df["country_cluster"]))),
            "mejor_epoca": mejor_ep, "epocas": len(hist), "mejor_perdida_val": mejor, "auc_val": mejor_auc,
            "efectos": efectos, "_marg": marg, "_iso": iso, "_d": d, "_ruta_pesos": ruta,
            "_net": net, "_X": X, "_T": Tall}


def plausibilidad_c2(res: Dict) -> Dict:
    """Criterio C2 (Sección 3.8): suma de efectos aislados, mortalidad basal del modelo (todas las
    intervenciones en 0) y efecto conjunto (todas en 1), en vidas por 1.000, sobre la población en que
    las 8 están definidas (5 países con módulo clínico, multíparas)."""
    net, X, d = res["_net"], res["_X"], res["_d"]
    net.eval()
    with torch.no_grad():
        phi = net.shared_trunk(X)
        base = net.baseline_head(phi)
        suma_h = sum(net.treatment_heads[k](phi) for k in range(net.num_treatments))
        p0 = torch.sigmoid(base).squeeze(1).numpy()
        p1 = torch.sigmoid(base + suma_h).squeeze(1).numpy()
    w = d["sample_weight"].values
    pob = ((d["country_code"] != "BR") & (d["is_firstborn"] == 0)).values
    basal = float(np.average(p0[pob], weights=w[pob]) * 1000)
    conjunto = float(np.average((p0 - p1)[pob], weights=w[pob]) * 1000)
    iso = res["_iso"]
    suma_aislados = 0.0
    for k in range(net.num_treatments):
        mk = pob & ~np.isnan(iso[:, k])
        suma_aislados += -float(np.average(iso[mk, k], weights=w[mk])) * 1000
    return {"basal_permil": basal, "efecto_conjunto_vidas": conjunto, "suma_aislados_vidas": suma_aislados,
            "suma_supera_basal": bool(suma_aislados > basal), "conjunto_respeta_basal": bool(conjunto <= basal)}


def _mascara_poblacion(d: pd.DataFrame, t: str) -> np.ndarray:
    if t == "optimal_birth_spacing":
        return (d["is_firstborn"] == 0).values
    if t in ("delivery_skilled", "prenatal_skilled", "tetanus_prenatal"):
        return (d["country_code"] != "BR").values
    return np.ones(len(d), dtype=bool)


def bootstrap_cates(res: Dict, n_boot: int = 100, semilla: int = 42, cluster: str = "country_cluster") -> Dict:
    """Bootstrap por conglomerado sobre los CATE fijos (mismo procedimiento que el cuaderno 05, celda 17,
    con el conglomerado único). No reentrena la red: no capta la variabilidad de entrenamiento."""
    d, marg = res["_d"], res["_marg"]
    w = d["sample_weight"].values
    cl = d[cluster].values
    uc = np.unique(cl)
    idx = {c: np.where(cl == c)[0] for c in uc}
    rng = np.random.RandomState(semilla)
    out = {t: [] for t in TRATAMIENTOS_RED}
    for _ in range(n_boot):
        bi = np.concatenate([idx[c] for c in rng.choice(uc, size=len(uc), replace=True)])
        db = d.iloc[bi]
        for k, t in enumerate(TRATAMIENTOS_RED):
            m = _mascara_poblacion(db, t) & ~np.isnan(marg[bi, k])
            out[t].append(-np.average(marg[bi, k][m], weights=w[bi][m]) * 1000)
    return {t: {"ee": float(np.std(v, ddof=1)), "ic95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]}
            for t, v in out.items()}
