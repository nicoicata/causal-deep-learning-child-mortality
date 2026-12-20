"""
proyecto_final.src.bloque_b
===========================
Paquete aditivo de las correcciones de código del Bloque B (informe del jurado, nov. 2026).

No modifica los cuadernos 01-07 ni ``src/data/multicausal.py``: reconstruye la megacohorte
con esas mismas funciones, verifica que coincide con el artefacto guardado y añade, en
funciones nuevas, las columnas y especificaciones que piden las correcciones B2-B16.
"""

from pathlib import Path

from ..config import PROCESSED_DIR, PROJECT_ROOT

RESULTADOS_DIR = PROJECT_ROOT / "resultados_bloque_B"
"""Tablas agregadas (efectos e intervalos, sin registros individuales). Se suben a git."""

ARTEFACTOS_DIR = PROCESSED_DIR / "bloque_b"
"""Artefactos por individuo (pesos, CATE, cohortes). Ignorados por .gitignore (B0)."""

SEMILLA_ORIGINAL = 42
SEMILLAS_B12_B13 = [42, 123, 456, 789, 1011, 2024, 3033, 4044, 5055, 6066]
"""Fijadas en B1: la original primero; las cuatro siguientes son las de cevae_uncertainty.py."""


def _sinteticos() -> bool:
    """True si se corre sobre datos sintéticos (variable de entorno CDL_DATOS_DIR, B16)."""
    import os
    return bool(os.environ.get("CDL_DATOS_DIR"))


SALIDAS_SINTETICAS_DIR = PROJECT_ROOT / "salidas_sinteticas"
"""Con datos sintéticos, resultados y artefactos van aquí (ignorado) y nunca a resultados_bloque_B/."""


def dir_resultados(correccion: str) -> Path:
    d = (SALIDAS_SINTETICAS_DIR / "resultados" if _sinteticos() else RESULTADOS_DIR) / correccion
    d.mkdir(parents=True, exist_ok=True)
    return d


def dir_artefactos() -> Path:
    d = SALIDAS_SINTETICAS_DIR / "artefactos" if _sinteticos() else ARTEFACTOS_DIR
    d.mkdir(parents=True, exist_ok=True)
    return d
