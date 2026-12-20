"""B1 - Corrida de referencia: reproduce con el código ACTUAL (copiado literal de los cuadernos)
(a) el -33,69 ‰ de educación (cuaderno 04, celda de código 17 = celda 18 en numeración 1-based),
(b) la Tabla 5.2 WLS (cuaderno 05, celda 5),
(c) Multi-Head TARNet semilla 42 (cuaderno 05, celdas 8, 11, 14 y 17), respetando el consumo del RNG.
No escribe nada en datasets/ (los pesos van a un archivo temporal)."""
import sys, time, json, tempfile
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn, torch.optim as optim
import statsmodels.formula.api as smf
from statsmodels.formula.api import wls
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from torch.utils.data import Dataset, DataLoader

ROOT = Path(sys.argv[1]); sys.path.insert(0, str(ROOT / "proyecto_final"))
from src.config import PROCESSED_DIR
OUT = {}
t0 = time.time()

# ---------------- (a) Cuaderno 04, celda 17 ----------------
df_regional = pd.read_parquet(PROCESSED_DIR / "multicausal_latin_america_highdim.parquet")
df_regional["cluster_unique"] = df_regional["country_code"].astype(str) + "_" + df_regional["cluster_id"].astype(str)
df_eval = df_regional.copy()
df_eval["childhood_residence"] = df_eval["childhood_residence"].fillna(df_eval["childhood_residence"].median())
df_eval["w_norm"] = df_eval["sample_weight"] / df_eval["sample_weight"].mean()
f_edu = "infant_mortality ~ treatment_maternal_edu + mother_birth_year + mother_age + C(childhood_residence) + C(country_region)"
m_edu = wls(f_edu, data=df_eval, weights=df_eval["w_norm"]).fit(cov_type="cluster", cov_kwds={"groups": df_eval["cluster_unique"]})
ci = m_edu.conf_int().loc["treatment_maternal_edu"]
OUT["nb04_educacion"] = dict(ate_permil=round(m_edu.params["treatment_maternal_edu"]*1000, 2),
                             se=round(m_edu.bse["treatment_maternal_edu"]*1000, 2),
                             ci=[round(ci.iloc[0]*1000, 2), round(ci.iloc[1]*1000, 2)], n=int(m_edu.nobs),
                             n_clusters=int(df_eval["cluster_unique"].nunique()))

# ---------------- (b) Cuaderno 05, celdas 2 y 5 ----------------
SEED = 42
np.random.seed(SEED); torch.manual_seed(SEED)
df_regional = pd.read_parquet(PROCESSED_DIR / "multicausal_latin_america_highdim.parquet")
df_regional["optimal_birth_spacing"] = (1 - df_regional["short_birth_interval"]).astype(int)
df_regional["is_multiparous"] = (df_regional["birth_order"] > 1).astype(int)
treatment_vars = ["optimal_birth_spacing", "toilet_flush", "delivery_skilled", "maternal_literacy",
                  "tetanus_prenatal", "water_piped", "prenatal_skilled", "treatment_maternal_edu"]
rows = []
for t_var in treatment_vars:
    if t_var == "optimal_birth_spacing":
        sub_df = df_regional[(df_regional["is_firstborn"] == 0) & df_regional[t_var].notna()].copy()
    elif t_var in ["delivery_skilled", "prenatal_skilled"]:
        sub_df = df_regional[(df_regional["country_code"] != "BR") & df_regional[t_var].notna()].copy()
    else:
        sub_df = df_regional[df_regional[t_var].notna()].copy()
    base_controls = ["household_assets_score", "urban_residence", "mother_age", "mother_birth_year", "child_female", "partner_agricultural"]
    if t_var == "optimal_birth_spacing":
        base_controls.extend(["birth_order", "previous_child_deaths"])
    all_needed = [t_var] + base_controls + ["childhood_residence", "country_region", "sample_weight", "cluster_id", "infant_mortality"]
    sub_df = sub_df.dropna(subset=all_needed).copy()
    formula = f"infant_mortality ~ {t_var} + " + " + ".join(base_controls) + " + C(childhood_residence) + C(country_region)"
    m = smf.wls(formula, data=sub_df, weights=sub_df["sample_weight"]).fit(cov_type="cluster", cov_kwds={"groups": sub_df["cluster_id"].values})
    lo, hi = m.conf_int().loc[t_var]
    rows.append(dict(variable=t_var, n=len(sub_df), vidas=round(-m.params[t_var]*1000, 2), se=round(m.bse[t_var]*1000, 2),
                     ic=[round(-hi*1000, 2), round(-lo*1000, 2)], p=float(m.pvalues[t_var])))
OUT["nb05_tabla_5_2_wls"] = rows

# ---------------- (c) Cuaderno 05, celdas 8, 11, 14, 17 ----------------
id_and_outcome_cols = ["cluster_id", "sample_weight", "country_code", "region", "country_region", "infant_mortality", "neonatal_mortality", "under5_mortality"]
survival_leakage_cols = ["has_health_card", "vaccine_bcg", "vaccine_polio1", "vaccine_measles", "living_children", "children_under5_in_hh", "household_members", "total_children_born"]
deterministic_cols = ["short_birth_interval", "birth_interval_months", "is_firstborn", "is_multiparous", "maternal_edu_years", "delivery_home_unskilled", "prenatal_none", "toilet_unimproved", "water_unimproved"]
non_cov = set(id_and_outcome_cols + survival_leakage_cols + deterministic_cols + treatment_vars)
covariate_cols = sorted([c for c in df_regional.columns if c not in non_cov and not c.startswith("cate_") and not c.startswith("synergy_") and not c.startswith("cer_") and not c.startswith("optimal_") and not c == "max_cer"])
assert len(covariate_cols) == 23
strat_key = df_regional["country_code"].astype(str) + "_" + df_regional["infant_mortality"].astype(str)
train_df, val_df = train_test_split(df_regional, test_size=0.20, random_state=SEED, stratify=strat_key)
residence_mode = float(train_df["childhood_residence"].mode()[0])
for d in (train_df, val_df, df_regional):
    d["childhood_residence"] = d["childhood_residence"].fillna(residence_mode)
scaler = StandardScaler()
X_train_norm = scaler.fit_transform(train_df[covariate_cols].values); X_val_norm = scaler.transform(val_df[covariate_cols].values)
def tens(d):
    raw = d[treatment_vars].values
    return (~np.isnan(raw)).astype(np.float32), np.nan_to_num(raw, nan=0.0).astype(np.float32)
M_train, T_train = tens(train_df); M_val, T_val = tens(val_df)
class CausalDataset(Dataset):
    def __init__(s, x, t, m, y, w):
        s.x = torch.tensor(x, dtype=torch.float32); s.t = torch.tensor(t, dtype=torch.float32); s.m = torch.tensor(m, dtype=torch.float32)
        s.y = torch.tensor(y, dtype=torch.float32).unsqueeze(1); s.w = torch.tensor(w, dtype=torch.float32).unsqueeze(1)
    def __len__(s): return len(s.x)
    def __getitem__(s, i): return s.x[i], s.t[i], s.m[i], s.y[i], s.w[i]
train_loader = DataLoader(CausalDataset(X_train_norm, T_train, M_train, train_df["infant_mortality"].values.astype(np.float32), train_df["sample_weight"].values.astype(np.float32)), batch_size=256, shuffle=True)
val_loader = DataLoader(CausalDataset(X_val_norm, T_val, M_val, val_df["infant_mortality"].values.astype(np.float32), val_df["sample_weight"].values.astype(np.float32)), batch_size=512, shuffle=False)
for t_name in treatment_vars:  # 5.3.4: regresiones logísticas de propensión (no consumen RNG de torch)
    if t_name == "optimal_birth_spacing": ms = (train_df["is_firstborn"] == 0).values
    elif t_name in ["delivery_skilled", "prenatal_skilled"]: ms = ((train_df["country_code"] != "BR") & train_df[t_name].notna()).values
    elif t_name == "tetanus_prenatal": ms = train_df[t_name].notna().values
    else: ms = np.ones(len(train_df), dtype=bool)
    LogisticRegression(max_iter=1000, random_state=SEED).fit(X_train_norm[ms], train_df.loc[ms, t_name].values.astype(int))

class MultiHeadTARNet(nn.Module):
    def __init__(self, in_features=23, num_treatments=8, hidden_dim=128, rep_dim=64, head_dim=32, dropout_rate=0.20):
        super().__init__(); self.num_treatments = num_treatments
        self.shared_trunk = nn.Sequential(nn.Linear(in_features, hidden_dim), nn.BatchNorm1d(hidden_dim), nn.ELU(), nn.Dropout(dropout_rate),
                                          nn.Linear(hidden_dim, rep_dim), nn.BatchNorm1d(rep_dim), nn.ELU(), nn.Dropout(dropout_rate / 2.0))
        self.baseline_head = nn.Sequential(nn.Linear(rep_dim, head_dim), nn.ELU(), nn.Linear(head_dim, 1))
        self.treatment_heads = nn.ModuleList([nn.Sequential(nn.Linear(rep_dim, head_dim), nn.ELU(), nn.Linear(head_dim, 1)) for _ in range(num_treatments)])
    def forward(self, x, t, m=None):
        phi = self.shared_trunk(x); base = self.baseline_head(phi); sh = torch.zeros_like(base)
        for k in range(self.num_treatments):
            h = self.treatment_heads[k](phi); sh = sh + ((m[:, k:k+1] if m is not None else 1) * t[:, k:k+1] * h)
        return torch.sigmoid(base + sh)
    def predict_marginal_cates(self, x, t):
        self.eval()
        with torch.no_grad():
            phi = self.shared_trunk(x); base = self.baseline_head(phi); ho = [self.treatment_heads[k](phi) for k in range(self.num_treatments)]
            tot = sum(t[:, k:k+1] * ho[k] for k in range(self.num_treatments)); out = []
            for k in range(self.num_treatments):
                no_k = base + tot - t[:, k:k+1] * ho[k]
                out.append((torch.sigmoid(no_k + ho[k]) - torch.sigmoid(no_k)).squeeze(1).numpy())
            return np.column_stack(out)

torch.manual_seed(SEED)
net = MultiHeadTARNet(in_features=len(covariate_cols), num_treatments=8)
_ = next(iter(train_loader))  # celda 11 consume una permutación del DataLoader
net.eval()
opt = optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
sch = optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=0.5, patience=3)
bce = nn.BCELoss(reduction="none"); best = float("inf"); best_ep = 0; pat = 0
wpath = Path(tempfile.gettempdir()) / "b1_ref_tarnet.pt"; hist = []
for ep in range(1, 36):
    net.train()
    for x_b, t_b, m_b, y_b, w_b in train_loader:
        opt.zero_grad(); l = bce(net(x_b, t_b, m_b), y_b); ((l * w_b).sum() / w_b.sum()).backward(); opt.step()
    net.eval(); va = 0; vw = 0; yt = []; yp = []
    with torch.no_grad():
        for x_b, t_b, m_b, y_b, w_b in val_loader:
            yh = net(x_b, t_b, m_b); va += (bce(yh, y_b) * w_b).sum().item(); vw += w_b.sum().item(); yt.append(y_b.numpy()); yp.append(yh.numpy())
    vl = va / vw; sch.step(vl); auc = roc_auc_score(np.concatenate(yt).ravel(), np.concatenate(yp).ravel()); hist.append((ep, round(vl, 5), round(auc, 4)))
    if vl < best: best, best_ep, best_auc, pat = vl, ep, auc, 0; torch.save(net.state_dict(), wpath)
    else: pat += 1
    if pat >= 7: break
net.load_state_dict(torch.load(wpath, weights_only=True))
X_all = torch.tensor(scaler.transform(df_regional[covariate_cols].values), dtype=torch.float32)
M_all, T_all = tens(df_regional)
cm = net.predict_marginal_cates(X_all, torch.tensor(T_all))
for k, tv in enumerate(treatment_vars): cm[df_regional[tv].isna().values, k] = np.nan
w = df_regional["sample_weight"].values; res = {}
for k, tv in enumerate(treatment_vars):
    msk = (df_regional["is_firstborn"] == 0).values if tv == "optimal_birth_spacing" else ((df_regional["country_code"] != "BR").values if tv in ["delivery_skilled", "prenatal_skilled"] else np.ones(len(w), bool))
    msk = msk & ~np.isnan(cm[:, k]); res[tv] = round(-float(np.average(cm[msk, k], weights=w[msk])) * 1000, 2)
OUT["nb05_tarnet_seed42"] = dict(best_epoch=best_ep, best_val_loss=round(best, 5), auc=round(best_auc, 4), cde_vidas=res, historia=hist)
OUT["tiempo_s"] = round(time.time() - t0, 1)
print(json.dumps(OUT, indent=1, ensure_ascii=False))
