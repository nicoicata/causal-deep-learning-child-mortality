"""
Módulo de Cuantificación de Incertidumbre y Variabilidad Estocástica para CEVAE
Proyecto de Grado: Causal Deep Learning en Mortalidad Infantil (DHS Program)

Este módulo implementa el protocolo de reentrenamiento multi-semilla independiente
para evaluar la variabilidad de optimización y partición del modelo CEVAE univariado.
Utiliza el protocolo idéntico al Micro-Paso 6.3 del Cuaderno 06:
- 150 épocas máximas con parada temprana (paciencia = 15 épocas)
- Optimizador AdamW (lr=1e-3, weight_decay=1e-4) y ReduceLROnPlateau
- Función de pérdida ELBO ponderada por pesos muestrales normalizados (sample_weight)
- Espacio pre-tratamiento depurado de 23 proxies (7 continuas, 16 binarias)
"""

import copy
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import scipy.stats as stats
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, Dataset


class CEVAEDataset(Dataset):
    """Conjunto de datos causal para CEVAE."""
    def __init__(self, X: np.ndarray, t: np.ndarray, y: np.ndarray, w: np.ndarray):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.t = torch.tensor(t, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.float32)
        self.w = torch.tensor(w, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.y)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return {
            "x": self.X[idx],
            "t": self.t[idx],
            "y": self.y[idx],
            "w": self.w[idx]
        }


class EncoderFactual(nn.Module):
    def __init__(self, input_dim: int, z_dim: int, hidden_dim: int):
        super().__init__()
        self.shared_net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim), nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ELU()
        )
        self.fc_mu = nn.Linear(hidden_dim, z_dim)
        self.fc_logvar = nn.Linear(hidden_dim, z_dim)

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.shared_net(torch.cat([x, t, y], dim=1))
        return self.fc_mu(h), self.fc_logvar(h)


class EncoderAuxiliary(nn.Module):
    def __init__(self, x_dim: int, z_dim: int, hidden_dim: int):
        super().__init__()
        self.shared_net = nn.Sequential(
            nn.Linear(x_dim, hidden_dim), nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ELU()
        )
        self.fc_mu = nn.Linear(hidden_dim, z_dim)
        self.fc_logvar = nn.Linear(hidden_dim, z_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.shared_net(x)
        return self.fc_mu(h), self.fc_logvar(h)


class DecoderX(nn.Module):
    def __init__(self, z_dim: int, cont_dim: int, bin_dim: int, hidden_dim: int):
        super().__init__()
        self.shared_net = nn.Sequential(
            nn.Linear(z_dim, hidden_dim), nn.ELU(),
            nn.Linear(hidden_dim, hidden_dim), nn.ELU()
        )
        self.fc_cont = nn.Linear(hidden_dim, cont_dim)
        self.fc_bin = nn.Linear(hidden_dim, bin_dim)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.shared_net(z)
        return self.fc_cont(h), self.fc_bin(h)


class DecoderT(nn.Module):
    def __init__(self, z_dim: int, hidden_dim: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(z_dim, hidden_dim // 2), nn.ELU(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class DecoderY(nn.Module):
    def __init__(self, z_dim: int, hidden_dim: int):
        super().__init__()
        self.head0 = nn.Sequential(
            nn.Linear(z_dim, hidden_dim // 2), nn.ELU(),
            nn.Linear(hidden_dim // 2, 1)
        )
        self.head1 = nn.Sequential(
            nn.Linear(z_dim, hidden_dim // 2), nn.ELU(),
            nn.Linear(hidden_dim // 2, 1)
        )

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.head0(z), self.head1(z)


class CEVAE(nn.Module):
    """Arquitectura CEVAE según Louizos et al. (2017)."""
    def __init__(self, x_dim: int, cont_dim: int, bin_dim: int, z_dim: int = 20, hidden_dim: int = 64):
        super().__init__()
        self.z_dim = z_dim
        self.q_z_xty = EncoderFactual(x_dim + 2, z_dim, hidden_dim)
        self.q_z_x = EncoderAuxiliary(x_dim, z_dim, hidden_dim)
        self.p_x_z = DecoderX(z_dim, cont_dim, bin_dim, hidden_dim)
        self.p_t_z = DecoderT(z_dim, hidden_dim)
        self.p_y_tz = DecoderY(z_dim, hidden_dim)

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> Dict[str, torch.Tensor]:
        mu_f, logvar_f = self.q_z_xty(x, t, y)
        z_sample = self.reparameterize(mu_f, logvar_f)
        mu_a, logvar_a = self.q_z_x(x)
        x_cont_recon, x_bin_logits = self.p_x_z(z_sample)
        t_logits = self.p_t_z(z_sample)
        y0_logits, y1_logits = self.p_y_tz(z_sample)
        return {
            "z": z_sample, "mu_f": mu_f, "logvar_f": logvar_f,
            "mu_a": mu_a, "logvar_a": logvar_a,
            "x_cont_mu": x_cont_recon, "x_bin_logits": x_bin_logits,
            "t_logits": t_logits, "y0_logits": y0_logits, "y1_logits": y1_logits
        }


def compute_cevae_loss(
    model: nn.Module, batch: Dict[str, torch.Tensor],
    device: torch.device, beta_kl: float = 1.0, beta_aux: float = 1.0, cont_dim: int = 7
) -> Tuple[torch.Tensor, Dict[str, float]]:
    """Calcula la pérdida ponderada del CEVAE con cota ELBO e indicador auxiliar."""
    x = batch["x"].to(device)
    t = batch["t"].to(device)
    y = batch["y"].to(device)
    w = batch["w"].to(device)

    out = model(x, t, y)

    # 1. Reconstrucción continua (MSE)
    x_cont_target = x[:, :cont_dim]
    loss_x_cont = F.mse_loss(out["x_cont_mu"], x_cont_target, reduction="none").sum(dim=-1, keepdim=True)

    # 2. Reconstrucción binaria (BCE logits)
    x_bin_target = x[:, cont_dim:]
    loss_x_bin = F.binary_cross_entropy_with_logits(out["x_bin_logits"], x_bin_target, reduction="none").sum(dim=-1, keepdim=True)

    # 3. Propensión de tratamiento
    loss_t = F.binary_cross_entropy_with_logits(out["t_logits"], t, reduction="none")

    # 4. Desenlace factual condicional
    loss_y0 = F.binary_cross_entropy_with_logits(out["y0_logits"], y, reduction="none")
    loss_y1 = F.binary_cross_entropy_with_logits(out["y1_logits"], y, reduction="none")
    loss_y = (1.0 - t) * loss_y0 + t * loss_y1

    # 5. Regularización KL al prior estándar N(0, I)
    kl_prior = -0.5 * torch.sum(
        1.0 + out["logvar_f"] - out["mu_f"].pow(2) - out["logvar_f"].exp(),
        dim=-1, keepdim=True
    )

    # 6. Divergencia KL de alineación auxiliar
    var_f = out["logvar_f"].exp()
    var_a = out["logvar_a"].exp()
    kl_aux = 0.5 * torch.sum(
        out["logvar_a"] - out["logvar_f"] + (var_f + (out["mu_f"] - out["mu_a"]).pow(2)) / (var_a + 1e-8) - 1.0,
        dim=-1, keepdim=True
    )

    recon_total = loss_x_cont + loss_x_bin + loss_t + loss_y
    elbo_per_sample = recon_total + beta_kl * kl_prior
    total_per_sample = elbo_per_sample + beta_aux * kl_aux
    weighted_total_loss = torch.mean(w * total_per_sample)

    metrics = {
        "loss": weighted_total_loss.item(),
        "recon_total": torch.mean(w * recon_total).item(),
        "kl_prior": torch.mean(w * kl_prior).item(),
        "kl_aux": torch.mean(w * kl_aux).item()
    }
    return weighted_total_loss, metrics


def train_single_seed(
    df_regional: pd.DataFrame,
    ordered_proxy_cols: List[str],
    continuous_cols: List[str],
    binary_cols: List[str],
    seed: int,
    device: torch.device,
    max_epochs: int = 150,
    patience: int = 15,
    batch_size: int = 128
) -> Dict[str, float]:
    """Entrena un CEVAE univariado con una semilla aleatoria específica y calcula el ATE."""
    np.random.seed(seed)
    torch.manual_seed(seed)

    strat_group = df_regional["treatment_maternal_edu"].astype(str) + "_" + df_regional["infant_mortality"].astype(str)
    train_df, temp_df = train_test_split(df_regional, test_size=0.30, random_state=seed, stratify=strat_group)
    strat_temp = strat_group.loc[temp_df.index]
    val_df, _ = train_test_split(temp_df, test_size=0.50, random_state=seed, stratify=strat_temp)

    scaler = StandardScaler()
    scaler.fit(train_df[continuous_cols])

    def transform_df(sub_df):
        xc = scaler.transform(sub_df[continuous_cols])
        xb = sub_df[binary_cols].values
        return np.hstack([xc, xb]).astype(np.float32)

    X_train_np = transform_df(train_df)
    X_val_np = transform_df(val_df)
    X_full_np = transform_df(df_regional)

    w_train_np = train_df["sample_weight"].values.reshape(-1, 1).astype(np.float32)
    w_train_norm = (w_train_np / np.mean(w_train_np)).astype(np.float32)

    w_val_np = val_df["sample_weight"].values.reshape(-1, 1).astype(np.float32)
    w_val_norm = (w_val_np / np.mean(w_val_np)).astype(np.float32)

    t_train_np = train_df["treatment_maternal_edu"].values.reshape(-1, 1).astype(np.float32)
    y_train_np = train_df["infant_mortality"].values.reshape(-1, 1).astype(np.float32)
    t_val_np = val_df["treatment_maternal_edu"].values.reshape(-1, 1).astype(np.float32)
    y_val_np = val_df["infant_mortality"].values.reshape(-1, 1).astype(np.float32)

    train_dataset = CEVAEDataset(X_train_np, t_train_np, y_train_np, w_train_norm)
    val_dataset = CEVAEDataset(X_val_np, t_val_np, y_val_np, w_val_norm)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, drop_last=False)

    # Inicialización del modelo
    model = CEVAE(
        x_dim=len(ordered_proxy_cols),
        cont_dim=len(continuous_cols),
        bin_dim=len(binary_cols),
        z_dim=20,
        hidden_dim=64
    ).to(device)

    optimizer = optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="min", factor=0.5, patience=4, min_lr=1e-5)

    best_val_loss = float("inf")
    best_weights = None
    best_epoch = 0
    epochs_no_imp = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for batch in train_loader:
            optimizer.zero_grad()
            loss, _ = compute_cevae_loss(model, batch, device=device, cont_dim=len(continuous_cols))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
            optimizer.step()

        model.eval()
        val_loss_acc, n_val = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                _, b_metrics = compute_cevae_loss(model, batch, device=device, cont_dim=len(continuous_cols))
                bs = len(batch["x"])
                val_loss_acc += b_metrics["loss"] * bs
                n_val += bs
        val_loss = val_loss_acc / n_val
        scheduler.step(val_loss)

        if val_loss < best_val_loss - 1e-4:
            best_val_loss = val_loss
            best_weights = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            epochs_no_imp = 0
        else:
            epochs_no_imp += 1

        if epochs_no_imp >= patience:
            break

    # Carga de mejores pesos y estimación de ATE sobre cohorte completa
    model.load_state_dict(best_weights)
    model.eval()
    with torch.no_grad():
        x_tensor = torch.tensor(X_full_np, dtype=torch.float32).to(device)
        mu_a, _ = model.q_z_x(x_tensor)
        y0_logits, y1_logits = model.p_y_tz(mu_a)
        y0_prob = torch.sigmoid(y0_logits).cpu().numpy().flatten()
        y1_prob = torch.sigmoid(y1_logits).cpu().numpy().flatten()
        ite = y1_prob - y0_prob
        w_full = df_regional["sample_weight"].values
        ate_permil = float(np.average(ite, weights=w_full) * 1000.0)

    return {
        "seed": seed,
        "best_epoch": best_epoch,
        "stopped_epoch": epoch,
        "best_val_loss": round(best_val_loss, 4),
        "ate_permil": round(ate_permil, 2)
    }


def run_multiseed_evaluation(
    processed_dir: Path,
    seeds: List[int] = [42, 123, 456, 789, 1011],
    output_json_path: Path = None
) -> Dict:
    """Ejecuta la evaluación multi-semilla completa y guarda el artefacto de incertidumbre."""
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data_path = processed_dir / "multicausal_latin_america_highdim.parquet"
    df_regional = pd.read_parquet(data_path)

    # Purga estricta de fuga y no determinismo (Punto 6.4)
    survival_leakage_cols = [
        "has_health_card", "vaccine_bcg", "vaccine_polio1", "vaccine_measles",
        "living_children", "children_under5_in_hh", "household_members",
        "total_children_born"
    ]
    deterministic_cols = [
        "short_birth_interval", "birth_interval_months", "is_firstborn", "is_multiparous",
        "maternal_edu_years", "delivery_home_unskilled", "prenatal_none",
        "toilet_unimproved", "water_unimproved"
    ]
    id_and_outcome_cols = [
        "cluster_id", "country_code", "country_region", "region", "sample_weight",
        "infant_mortality", "neonatal_mortality", "under5_mortality"
    ]
    treatment_vars = [
        "optimal_birth_spacing", "toilet_flush", "delivery_skilled",
        "treatment_maternal_edu", "maternal_literacy", "tetanus_prenatal",
        "water_piped", "prenatal_skilled"
    ]
    non_proxy_cols = set(
        id_and_outcome_cols + survival_leakage_cols + deterministic_cols +
        [c for c in treatment_vars if c in df_regional.columns]
    )
    proxy_cols = sorted([col for col in df_regional.columns if col not in non_proxy_cols])
    if "childhood_residence" in proxy_cols and df_regional["childhood_residence"].isna().any():
        mode_val = float(df_regional["childhood_residence"].mode()[0])
        df_regional["childhood_residence"] = df_regional["childhood_residence"].fillna(mode_val)

    continuous_cols = [c for c in proxy_cols if df_regional[c].nunique() > 2]
    binary_cols = [c for c in proxy_cols if df_regional[c].nunique() <= 2]
    ordered_proxy_cols = continuous_cols + binary_cols

    print(f"Iniciando evaluación multi-semilla CEVAE con {len(seeds)} semillas: {seeds}")
    results = []
    for s in seeds:
        res = train_single_seed(
            df_regional, ordered_proxy_cols, continuous_cols, binary_cols,
            seed=s, device=device, max_epochs=150, patience=15
        )
        results.append(res)
        print(f"• Semilla {s:4d} finalizada (Épocas: {res['best_epoch']:2d}/{res['stopped_epoch']:2d}, Val Loss: {res['best_val_loss']:.4f}) -> ATE: {res['ate_permil']:+.2f} ‰")

    ates = [r["ate_permil"] for r in results]
    mean_ate = float(np.mean(ates))
    std_between_models = float(np.std(ates, ddof=1))
    se_mean = float(std_between_models / np.sqrt(len(ates)))

    # Banda t-Student de la precisión de la media de 5 modelos (NO es un IC muestral poblacional)
    t_crit = float(stats.t.ppf(0.975, df=len(seeds) - 1))
    ci_low = float(mean_ate - t_crit * se_mean)
    ci_high = float(mean_ate + t_crit * se_mean)

    elapsed = time.time() - t0
    output_data = {
        "seeds": seeds,
        "seed_ates_permil": ates,
        "mean_ate_permil": mean_ate,
        "std_between_models_permil": std_between_models,
        "se_mean_permil": se_mean,
        "ci_95_t_student": [ci_low, ci_high],
        "detailed_results": results,
        "time_seconds": elapsed,
        "hyperparameters": {
            "max_epochs": 150,
            "patience": 15,
            "learning_rate": 1e-3,
            "weight_decay": 1e-4,
            "proxies_count": len(ordered_proxy_cols)
        }
    }

    if output_json_path is not None:
        with open(output_json_path, "w", encoding="utf-8") as f:
            json.dump(output_data, f, indent=2)
        print(f"\nArtefacto de incertidumbre multi-semilla guardado exitosamente en:\n  {output_json_path}")

    return output_data


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    processed = project_root / "datasets" / "processed"
    out_file = processed / "cevae_multiseed_uncertainty.json"
    run_multiseed_evaluation(processed_dir=processed, output_json_path=out_file)
