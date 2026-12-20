"""
Generador de datos sintéticos con el esquema del archivo de nacimientos (BR) del DHS (B16).

Los datos se generan de forma PURAMENTE ALEATORIA a partir de distribuciones fijadas en este archivo:
no se leen, remuestrean ni ajustan registros reales, ni se usan frecuencias de los microdatos. Por eso
no contienen información de ninguna persona y la canalización puede correr sin la licencia DHS.

Escribe ``<destino>/<PAÍS>/<PAÍS>BR01.parquet`` para los 6 países con las columnas que usan
``src/data/multicausal.py`` y ``src/bloque_b/datos.py``. Uso:

    python -m src.bloque_b.sinteticos --destino datasets_sinteticos --n-madres 800
    set CDL_DATOS_DIR=datasets_sinteticos   (PowerShell: $env:CDL_DATOS_DIR = "datasets_sinteticos")
    python scripts/bloque_b/b3_victora.py
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

PAISES = ["BO", "CO", "PE", "BR", "DR", "GU"]
AÑO_ENCUESTA = {"BO": 89, "CO": 86, "PE": 86, "BR": 86, "DR": 86, "GU": 87}


def generar_pais(pais: str, n_madres: int, rng: np.random.Generator) -> pd.DataFrame:
    v008 = (AÑO_ENCUESTA[pais] * 12) + int(rng.integers(1, 12))          # fecha de entrevista (CMC)
    filas = []
    n_cl = max(10, n_madres // 12)
    for j in range(n_madres):
        cluster = int(rng.integers(1, n_cl + 1))
        edad_madre = int(rng.integers(18, 45))
        v011 = v008 - edad_madre * 12 - int(rng.integers(0, 12))       # nacimiento de la madre (CMC)
        n_hijos = int(rng.choice([1, 2, 3], p=[0.6, 0.32, 0.08]))
        educ = int(rng.choice([0, 1, 2, 3], p=[0.25, 0.45, 0.25, 0.05]))
        hogar = {
            "v001": cluster, "v002": int(rng.integers(1, 200)), "v003": 1,
            "v005": int(rng.integers(300_000, 2_000_000)), "v010": 1900 + v011 // 12 if v011 // 12 < 100 else v011 // 12,
            "v011": v011, "v101": int(rng.integers(1, 6)), "v102": int(rng.integers(1, 3)),
            "v103": float(rng.integers(1, 4)), "v106": float(educ), "v133": float(educ * 4 + rng.integers(0, 4)),
            "v108": float(rng.integers(0, 2) if educ < 2 else 1), "v113": float(rng.integers(1, 10)),
            "v116": float(rng.integers(1, 5)), "v110": float(rng.integers(0, 2)), "v111": float(rng.integers(0, 2)),
            "v123": float(rng.integers(0, 2)), "v124": float(rng.integers(0, 2)), "v125": float(rng.integers(0, 2)),
            "v126": float(rng.integers(0, 2)), "v701": float(rng.integers(0, 4)), "v705": float(rng.integers(0, 10)),
            "v714": float(rng.integers(0, 2)), "v206": 0, "v207": 0, "v212": float(edad_madre - int(rng.integers(0, 8))),
            "caseid": f"{cluster:8d}{j:4d}  1",
        }
        hogar["v010"] = (v011 - 1) // 12
        # nacimientos de la madre (del más antiguo al más reciente), con un intervalo aleatorio
        b3 = v008 - int(rng.integers(12, 60))
        nac = []
        for k in range(n_hijos):
            nac.append(b3)
            b3 = b3 - int(rng.integers(12, 48))
        nac = sorted(nac)
        for k, b3k in enumerate(nac):
            muerto = rng.random() < 0.07
            filas.append({**hogar, "v008": v008, "b3": b3k, "b2": (b3k - 1) // 12, "bord": k + 1,
                          "b0": 0, "b4": int(rng.integers(1, 3)), "b5": 0 if muerto else 1,
                          "b7": float(rng.integers(0, 24)) if muerto else np.nan,
                          "b11": float(b3k - nac[k - 1]) if k > 0 else np.nan,
                          "v201": n_hijos,
                          "m1": float(rng.integers(0, 2)) if pais != "BR" or rng.random() < 0.5 else np.nan,
                          "m2": float(rng.integers(0, 5)) if pais != "BR" else np.nan,
                          "m3": float(rng.integers(0, 6)) if pais != "BR" else np.nan})
    return pd.DataFrame(filas)


def generar(destino: Path, n_madres: int = 800, semilla: int = 12345) -> None:
    rng = np.random.default_rng(semilla)
    for pais in PAISES:
        d = generar_pais(pais, n_madres, rng)
        (destino / pais).mkdir(parents=True, exist_ok=True)
        d.to_parquet(destino / pais / f"{pais}BR01.parquet", index=False)
        print(f"{pais}: {len(d)} nacimientos sintéticos -> {destino / pais}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--destino", type=Path, required=True)
    ap.add_argument("--n-madres", type=int, default=800)
    ap.add_argument("--semilla", type=int, default=12345)
    a = ap.parse_args()
    generar(a.destino, a.n_madres, a.semilla)
