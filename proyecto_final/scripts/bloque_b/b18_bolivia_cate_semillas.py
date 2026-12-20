"""B18 (punto 16): Tabla 4.2 de Bolivia (CATE ponderados por estratos) con 10 semillas.

Copia literal de las celdas 2, 5, 8, 11, 14 y 17 del cuaderno 03 (TARNet y Dragonnet de educación en Bolivia),
con la semilla como parámetro. Se respeta el orden de consumo del generador de torch:
manual_seed → DataLoader y primer lote → TARNet → entrenamiento (70 épocas) → Dragonnet → entrenamiento → CATE.
La partición es la del cuaderno: GroupShuffleSplit 80/20 por cluster_id (único dentro de Bolivia), random_state = semilla.
Semillas: la original del cuaderno (21092026) primero, como verificación, y después las 10 de B12.
Uso: .venv/Scripts/python.exe scripts/bloque_b/b18_bolivia_cate_semillas.py
"""
import multiprocessing as mp
import sys
import time

import numpy as np
import pandas as pd
from scipy import stats

from comun import Cronometro, guardar_json

SEMILLA_ORIGINAL = 21092026
VIGENTE = {  # salida guardada de la celda 17 del cuaderno 03 (CATE por 1.000, signo del ATE)
    "Infancia: Ciudad": (-51.026618, -52.237026), "Infancia: Pueblo": (-47.233753, -43.406259),
    "Infancia: Campo": (-46.173058, -29.032151), "Región: Altiplano": (-44.287888, -36.501855),
    "Región: Valle": (-54.450641, -42.401104), "Región: Llanos": (-46.300105, -39.721855),
    "Edad Materna: < 20 años": (-83.796360, -81.703469), "Edad Materna: 20-34 años": (-50.327892, -42.885987),
    "Edad Materna: >= 35 años": (-12.375743, 5.913535), "Sexo: Femenino": (-47.080406, -41.106835),
    "Sexo: Masculino": (-48.257328, -37.139292)}


def correr(seed):
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Dataset
    from sklearn.model_selection import GroupShuffleSplit
    from sklearn.preprocessing import StandardScaler
    from src.config import PROCESSED_DIR
    torch.set_num_threads(1)
    t0 = time.time()
    # --- celda 2 ---
    torch.manual_seed(seed)
    device = torch.device("cpu")
    ch = pd.read_parquet(PROCESSED_DIR / "BO" / "BOBR01_harmonized.parquet")
    ch["childhood_pueblo"] = (ch["childhood_residence"] == 2).astype(float)
    ch["childhood_campo"] = (ch["childhood_residence"] == 3).astype(float)
    ch["region_valle"] = (ch["region"] == 2).astype(float)
    ch["region_llanos"] = (ch["region"] == 3).astype(float)
    X = ch[["mother_birth_year", "mother_age", "child_female", "childhood_pueblo", "childhood_campo",
            "region_valle", "region_llanos"]].copy()
    T, Y, W = ch["treatment_maternal_edu"].copy(), ch["infant_mortality"].copy(), ch["sample_weight"].copy()
    tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=seed).split(X, T, groups=ch["cluster_id"]))
    Xtr, Xte = X.iloc[tr].copy(), X.iloc[te].copy()
    sc = StandardScaler(); cc = ["mother_birth_year", "mother_age"]
    Xtrs, Xtes = Xtr.copy(), Xte.copy()
    Xtrs[cc] = sc.fit_transform(Xtr[cc]); Xtes[cc] = sc.transform(Xte[cc])
    f = lambda a: torch.tensor(a, dtype=torch.float32)
    xtr, ttr, ytr, wtr = f(Xtrs.values), f(T.iloc[tr].values).unsqueeze(1), f(Y.iloc[tr].values).unsqueeze(1), f(W.iloc[tr].values).unsqueeze(1)
    xte, tte, yte, wte = f(Xtes.values), f(T.iloc[te].values).unsqueeze(1), f(Y.iloc[te].values).unsqueeze(1), f(W.iloc[te].values).unsqueeze(1)

    class CausalDataset(Dataset):
        def __init__(self, x, t, y, w): self.x, self.t, self.y, self.w = x, t, y, w
        def __len__(self): return len(self.x)
        def __getitem__(self, i): return self.x[i], self.t[i], self.y[i], self.w[i]

    train_loader = DataLoader(CausalDataset(xtr, ttr, ytr, wtr), batch_size=64, shuffle=True)
    test_loader = DataLoader(CausalDataset(xte, tte, yte, wte), batch_size=64, shuffle=False)
    next(iter(train_loader))

    # --- celda 5 ---
    def cabezal(s, h, d):
        return nn.Sequential(nn.Linear(s, h), nn.ELU(), nn.Dropout(d), nn.Linear(h, 1), nn.Sigmoid())

    class TARNet(nn.Module):
        def __init__(self, input_dim, shared_dim=64, hypo_dim=32, dropout_rate=0.1):
            super().__init__()
            self.shared_net = nn.Sequential(nn.Linear(input_dim, shared_dim), nn.ELU(), nn.Dropout(dropout_rate),
                                            nn.Linear(shared_dim, shared_dim), nn.ELU(), nn.Dropout(dropout_rate))
            self.head_0 = cabezal(shared_dim, hypo_dim, dropout_rate)
            self.head_1 = cabezal(shared_dim, hypo_dim, dropout_rate)

        def forward(self, x, t=None):
            phi = self.shared_net(x); y0 = self.head_0(phi); y1 = self.head_1(phi)
            if t is not None:
                return torch.where(t == 1, y1, y0), y0, y1, phi
            return y0, y1, phi

    class Dragonnet(nn.Module):
        def __init__(self, input_dim, shared_dim=64, hypo_dim=32, dropout_rate=0.1):
            super().__init__()
            self.shared_net = nn.Sequential(nn.Linear(input_dim, shared_dim), nn.ELU(), nn.Dropout(dropout_rate),
                                            nn.Linear(shared_dim, shared_dim), nn.ELU(), nn.Dropout(dropout_rate))
            self.head_0 = cabezal(shared_dim, hypo_dim, dropout_rate)
            self.head_1 = cabezal(shared_dim, hypo_dim, dropout_rate)
            self.propensity_head = cabezal(shared_dim, hypo_dim, dropout_rate)

        def forward(self, x, t=None):
            phi = self.shared_net(x); tp = self.propensity_head(phi); y0 = self.head_0(phi); y1 = self.head_1(phi)
            if t is not None:
                return torch.where(t == 1, y1, y0), y0, y1, tp, phi
            return y0, y1, tp, phi

    model = TARNet(input_dim=xtr.shape[1]).to(device)
    model.eval()
    with torch.no_grad():
        model(xtr[0:8], ttr[0:8])

    # --- celda 8 ---
    def loss_function(yp, y, w):
        return (w * torch.nn.functional.binary_cross_entropy(yp, y, reduction="none")).sum() / w.sum()

    def entrenar(m, perdida, opt, sch):
        for _ in range(70):
            m.train()
            for bx, bt, by, bw in train_loader:
                opt.zero_grad(); l = perdida(m, bx, bt, by, bw); l.backward(); opt.step()
            m.eval(); vl = 0.0
            with torch.no_grad():
                for bx, bt, by, bw in test_loader:
                    vl += perdida(m, bx, bt, by, bw).item()
            sch.step(vl / len(test_loader))

    def p_tar(m, bx, bt, by, bw):
        yp, _, _, _ = m(bx, bt); return loss_function(yp, by, bw)

    def p_drag(m, bx, bt, by, bw):
        yp, _, _, tp, _ = m(bx, bt); return loss_function(yp, by, bw) + 1.0 * loss_function(tp, bt, bw)

    opt = torch.optim.Adam(model.parameters(), lr=5e-4, weight_decay=5e-4)
    entrenar(model, p_tar, opt, torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=10, min_lr=1e-6))
    # --- celdas 11 y 14 ---
    md = Dragonnet(input_dim=xtr.shape[1]).to(device)
    md.eval()
    with torch.no_grad():
        md(xtr[0:8], ttr[0:8])
    optd = torch.optim.Adam(md.parameters(), lr=5e-4, weight_decay=5e-4)
    entrenar(md, p_drag, optd, torch.optim.lr_scheduler.ReduceLROnPlateau(optd, mode="min", factor=0.5, patience=10, min_lr=1e-6))
    # --- celda 17 ---
    model.eval(); md.eval(); a, b, c, d = [], [], [], []
    with torch.no_grad():
        for bx, _, _, _ in test_loader:
            y0, y1, _ = model(bx); a.append(y0); b.append(y1)
            y0d, y1d, _, _ = md(bx); c.append(y0d); d.append(y1d)
    ite_t = (torch.cat(b) - torch.cat(a)).numpy().flatten()
    ite_d = (torch.cat(d) - torch.cat(c)).numpy().flatten()
    ev = Xte.copy().reset_index(drop=True)
    ev["w"] = W.iloc[te].values
    estratos = {
        "Infancia: Ciudad": (ev.childhood_pueblo == 0) & (ev.childhood_campo == 0), "Infancia: Pueblo": ev.childhood_pueblo == 1,
        "Infancia: Campo": ev.childhood_campo == 1, "Región: Altiplano": (ev.region_valle == 0) & (ev.region_llanos == 0),
        "Región: Valle": ev.region_valle == 1, "Región: Llanos": ev.region_llanos == 1,
        "Edad Materna: < 20 años": ev.mother_age < 20, "Edad Materna: 20-34 años": (ev.mother_age >= 20) & (ev.mother_age <= 34),
        "Edad Materna: >= 35 años": ev.mother_age >= 35, "Sexo: Femenino": ev.child_female == 1, "Sexo: Masculino": ev.child_female == 0}
    filas = []
    w = ev["w"].values
    filas.append({"semilla": seed, "estrato": "Total (ATE)", "n": len(ev),
                  "cate_tarnet": np.average(ite_t, weights=w) * 1000, "cate_dragonnet": np.average(ite_d, weights=w) * 1000})
    for nombre, mk in estratos.items():
        mk = mk.values
        filas.append({"semilla": seed, "estrato": nombre, "n": int(mk.sum()),
                      "cate_tarnet": np.average(ite_t[mk], weights=w[mk]) * 1000,
                      "cate_dragonnet": np.average(ite_d[mk], weights=w[mk]) * 1000})
    print(f"semilla {seed}: ATE TARNet {filas[0]['cate_tarnet']:+.2f} Dragonnet {filas[0]['cate_dragonnet']:+.2f} "
          f"({time.time() - t0:.0f} s)", flush=True)
    return filas


def resumir(por, semillas):
    sub = por[por.semilla.isin(semillas)]
    out = []
    tc = stats.t.ppf(0.975, len(semillas) - 1)
    for est, g in sub.groupby("estrato", sort=False):
        fila = {"estrato": est, "n_semillas": len(g), "n_medio": g["n"].mean()}
        for mdl in ["tarnet", "dragonnet"]:
            v = -g[f"cate_{mdl}"].values   # vidas salvadas por 1.000
            m, s = v.mean(), v.std(ddof=1)
            fila.update({f"{mdl}_media": m, f"{mdl}_de": s, f"{mdl}_min": v.min(), f"{mdl}_max": v.max(),
                         f"{mdl}_ic95_inf": m - tc * s / np.sqrt(len(v)), f"{mdl}_ic95_sup": m + tc * s / np.sqrt(len(v)),
                         f"{mdl}_signo_estable": bool((v > 0).all() or (v < 0).all())})
        dif = -(g["cate_dragonnet"].values - g["cate_tarnet"].values)   # Dragonnet − TARNet, en vidas, emparejada por semilla
        md, sd = dif.mean(), dif.std(ddof=1)
        fila.update({"dragonnet_menos_tarnet_media": md, "dragonnet_menos_tarnet_de": sd,
                     "dragonnet_menos_tarnet_ic95_inf": md - tc * sd / np.sqrt(len(dif)),
                     "dragonnet_menos_tarnet_ic95_sup": md + tc * sd / np.sqrt(len(dif)),
                     "semillas_dragonnet_menor": int((dif < 0).sum())})
        out.append(fila)
    return pd.DataFrame(out)


if __name__ == "__main__":
    from src.bloque_b import SEMILLAS_B12_B13, dir_resultados
    reloj = Cronometro()
    OUT = dir_resultados("B18")
    semillas = [SEMILLA_ORIGINAL] + list(SEMILLAS_B12_B13)
    with mp.get_context("spawn").Pool(min(11, len(semillas))) as pool:
        por = pd.DataFrame([f for filas in pool.map(correr, semillas, chunksize=1) for f in filas])
    orig = por[por.semilla == SEMILLA_ORIGINAL].set_index("estrato")
    dif = max(max(abs(orig.loc[e, "cate_tarnet"] - vt), abs(orig.loc[e, "cate_dragonnet"] - vd)) for e, (vt, vd) in VIGENTE.items())
    por.to_csv(OUT / "cate_bolivia_por_semilla_B18.csv", index=False, float_format="%.4f")
    r10 = resumir(por, SEMILLAS_B12_B13)
    r11 = resumir(por, semillas)
    r10.to_csv(OUT / "cate_bolivia_10_semillas_B18.csv", index=False, float_format="%.4f")
    r11.to_csv(OUT / "cate_bolivia_11_semillas_con_original_B18.csv", index=False, float_format="%.4f")
    guardar_json({"semilla_original": SEMILLA_ORIGINAL, "semillas_B12": list(SEMILLAS_B12_B13),
                  "max_diferencia_original_frente_a_cuaderno_permil": float(dif), "tiempo_s": reloj()},
                 OUT / "B18_resumen.json")
    pd.set_option("display.width", 250)
    print("máx. |Δ| semilla original frente al cuaderno 03:", round(dif, 4))
    print(r10.round(2).to_string(index=False))
    print("tiempo_s", reloj())
