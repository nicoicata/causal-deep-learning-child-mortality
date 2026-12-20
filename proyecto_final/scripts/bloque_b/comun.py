"""Utilidades comunes de los scripts del Bloque B: ruta del paquete y escritura de resultados."""
import json
import sys
import time
from pathlib import Path

PROYECTO_FINAL = Path(__file__).resolve().parents[2]
if str(PROYECTO_FINAL) not in sys.path:
    sys.path.insert(0, str(PROYECTO_FINAL))


def guardar_json(obj, ruta: Path):
    ruta.parent.mkdir(parents=True, exist_ok=True)
    with open(ruta, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, ensure_ascii=False, default=float)


class Cronometro:
    def __init__(self):
        self.t0 = time.time()

    def __call__(self) -> float:
        return round(time.time() - self.t0, 1)
