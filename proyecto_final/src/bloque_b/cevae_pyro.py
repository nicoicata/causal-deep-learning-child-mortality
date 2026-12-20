"""
CEVAE de un tratamiento con la implementación de referencia ``pyro.contrib.cevae`` (Pyro 1.9.2) — ajuste de B13.

Reemplaza al CEVAE propio de ``src/bloque_b/cevae.py``, que se conserva sin cambios como artefacto histórico
porque no supera el banco semisintético (ajuste de B14): sesgo de +20 por 1.000 frente a −2,9 de Pyro.

Configuración por defecto de Pyro: latent_dim = 20, hidden_dim = 200, num_layers = 3, num_samples = 100,
outcome_dist = "bernoulli", num_epochs = 100, batch_size = 100, learning_rate = 1e-3,
learning_rate_decay = 0,1 y weight_decay = 1e-4.
Cambios necesarios para nuestros datos, declarados en el reporte:
1. Pyro modela todas las covariables como normales: se estandarizan todas (también las binarias) con la
   media y la DE del conjunto de entrenamiento.
2. Pyro no admite pesos muestrales: se entrena sin pesos y el ATE se calcula como media ponderada del ITE
   con ``sample_weight``.
3. Partición agrupada por conglomerado (B10), 70/15/15 como en B13. Pyro no tiene parada temprana, así que se
   entrena con el 70 % y los otros 30 % no intervienen en el ajuste.
4. Semilla: ``pyro.set_rng_seed(semilla)``.
"""

from __future__ import annotations

import numpy as np
import torch
from sklearn.model_selection import GroupShuffleSplit

CONFIG_PYRO = {"latent_dim": 20, "hidden_dim": 200, "num_layers": 3, "num_samples": 100, "num_epochs": 100,
               "batch_size": 100, "learning_rate": 1e-3, "learning_rate_decay": 0.1, "weight_decay": 1e-4}


def entrenar_pyro_matriz(Xv, t, y, w, grupos, semilla: int, num_hilos: int | None = None,
                         num_epochs: int | None = None) -> dict:
    import logging
    import pyro
    from pyro.contrib.cevae import CEVAE
    logging.getLogger().setLevel(logging.WARNING)
    if num_hilos:
        torch.set_num_threads(num_hilos)
    pyro.set_rng_seed(semilla)
    pyro.clear_param_store()
    Xv = np.asarray(Xv, dtype=np.float64)
    i_tr, i_tmp = next(GroupShuffleSplit(n_splits=1, test_size=0.30, random_state=semilla).split(Xv, groups=grupos))
    mu, sd = Xv[i_tr].mean(0), Xv[i_tr].std(0)
    sd[sd == 0] = 1.0
    Xs = torch.tensor((Xv - mu) / sd, dtype=torch.float32)
    T = torch.tensor(np.asarray(t, dtype=float), dtype=torch.float32)
    Y = torch.tensor(np.asarray(y, dtype=float), dtype=torch.float32)
    c = CONFIG_PYRO
    modelo = CEVAE(feature_dim=Xs.shape[1], outcome_dist="bernoulli", latent_dim=c["latent_dim"],
                   hidden_dim=c["hidden_dim"], num_layers=c["num_layers"], num_samples=c["num_samples"])
    idx = torch.tensor(i_tr)
    modelo.fit(Xs[idx], T[idx], Y[idx], num_epochs=num_epochs or c["num_epochs"], batch_size=c["batch_size"],
               learning_rate=c["learning_rate"], learning_rate_decay=c["learning_rate_decay"],
               weight_decay=c["weight_decay"], log_every=0)
    ite = modelo.ite(Xs, batch_size=2000).detach().numpy()
    return {"n_entrenamiento": int(len(i_tr)),
            "conglomerados_compartidos": int(len(set(grupos[i_tr]) & set(grupos[i_tmp]))), "_ite": ite}


def entrenar_cevae_pyro(df, t: str, semilla: int, num_hilos: int | None = None, num_epochs: int | None = None) -> dict:
    """Mismas covariables y población que el CEVAE de B13 (``matriz_covariables``): controles de B3 + indicadores de B11."""
    from .cevae import matriz_covariables
    sub, X, cont, binr, esp = matriz_covariables(df, t)
    r = entrenar_pyro_matriz(X.values, sub[t].values, sub["infant_mortality"].values, sub["sample_weight"].values,
                             sub["country_cluster"].values, semilla, num_hilos, num_epochs)
    ite = r.pop("_ite")
    ate = float(np.average(ite, weights=sub["sample_weight"].values))
    return {"intervencion": t, "semilla": semilla, "n": int(len(sub)), "n_covariables": int(X.shape[1]), **r,
            "ate_permil": ate * 1000, "vidas_por_1000": -ate * 1000}
