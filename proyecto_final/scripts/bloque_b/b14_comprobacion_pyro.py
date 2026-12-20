"""B14 ajuste: comprobación del CEVAE propio contra pyro.contrib.cevae (Pyro 1.9.2).

Pregunta: el sesgo de +20 por 1.000 del CEVAE en el escenario 2 (confusión observada), ¿viene del método
(CEVAE) o de nuestra implementación? En 5 réplicas del escenario 2 (mismas semillas de simulación que B14)
se comparan:
  - pyro.contrib.cevae.CEVAE (implementación de referencia de Louizos et al.), sin pesos (no los admite),
    configuración por defecto salvo num_epochs;
  - nuestro CEVAE (src/bloque_b/cevae.py) SIN pesos (w = 1), para comparar en igualdad de condiciones;
  - nuestro CEVAE con pesos (el de B14).
Efecto verdadero: −20 ‰ ponderado; se reporta también el verdadero sin ponderar.
pyro-ppl no está en requirements.txt: se instala solo para esta comprobación (pip install pyro-ppl==1.9.2).
"""
import sys
import time

import numpy as np
import pandas as pd
import torch

from comun import Cronometro, guardar_json
from src.bloque_b import dir_resultados
from src.bloque_b.datos import cargar_megacohorte_extendida
from src.bloque_b.semisintetico import columnas_ajuste, est_cevae, simular

EPOCAS_PYRO = int(sys.argv[1]) if len(sys.argv) > 1 else 30
SEMILLA_BASE = 20261125


def pyro_cevae(z, t, y, semilla):
    import pyro
    from pyro.contrib.cevae import CEVAE
    pyro.set_rng_seed(semilla)
    pyro.clear_param_store()
    X = z.values.astype(np.float32)
    X = (X - X.mean(0)) / (X.std(0) + 1e-8)
    x_t, t_t, y_t = torch.tensor(X), torch.tensor(t, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)
    m = CEVAE(feature_dim=X.shape[1], outcome_dist="bernoulli", latent_dim=20)
    m.fit(x_t, t_t, y_t, num_epochs=EPOCAS_PYRO, batch_size=100, learning_rate=1e-3, log_every=0)
    return m.ite(x_t).detach().numpy()


if __name__ == "__main__":
    torch.set_num_threads(8)
    reloj = Cronometro()
    OUT = dir_resultados("B14")
    df = cargar_megacohorte_extendida()
    w, g = df["sample_weight"].values, df["country_cluster"].values
    filas = []
    for r in range(5):
        sim = simular(df, "confusion", SEMILLA_BASE + r)
        cols = columnas_ajuste(sim["z"], omitir_educacion=False)
        t0 = time.time()
        ite_p = pyro_cevae(sim["z"][cols], sim["t"], sim["y"], 42)
        tp = time.time() - t0
        e_sp = est_cevae(sim["z"], sim["t"], sim["y"], np.ones_like(w), g, cols, semilla=42, num_hilos=8)[0]
        e_cp = est_cevae(sim["z"], sim["t"], sim["y"], w, g, cols, semilla=42, num_hilos=8)[0]
        fila = {"replica": r, "verdadero_ponderado": sim["efecto_verdadero"] * 1000,
                "verdadero_sin_pesos": sim["efecto_verdadero_sin_pesos"] * 1000,
                "pyro_ate_sin_pesos": float(ite_p.mean()) * 1000, "pyro_ate_ponderado": float(np.average(ite_p, weights=w)) * 1000,
                "propio_sin_pesos": e_sp * 1000, "propio_con_pesos": e_cp * 1000, "tiempo_pyro_s": round(tp, 1)}
        filas.append(fila)
        print({k: round(v, 2) for k, v in fila.items()}, flush=True)
    t = pd.DataFrame(filas)
    t.to_csv(OUT / "comprobacion_pyro_B14.csv", index=False, float_format="%.4f")
    res = {c: {"media": float(t[c].mean()), "de": float(t[c].std(ddof=1))} for c in t.columns if c != "replica"}
    res["sesgo_pyro_sin_pesos"] = float((t["pyro_ate_sin_pesos"] - t["verdadero_sin_pesos"]).mean())
    res["sesgo_propio_sin_pesos"] = float((t["propio_sin_pesos"] - t["verdadero_sin_pesos"]).mean())
    res["sesgo_propio_con_pesos"] = float((t["propio_con_pesos"] - t["verdadero_ponderado"]).mean())
    res["epocas_pyro"] = EPOCAS_PYRO
    res["tiempo_s"] = reloj()
    guardar_json(res, OUT / "comprobacion_pyro_B14.json")
    print({k: (round(v, 2) if isinstance(v, float) else v) for k, v in res.items() if k.startswith("sesgo")})
