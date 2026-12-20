"""Ejecuta las celdas de código de un cuaderno en una COPIA temporal del proyecto (B16).

Los cuadernos escriben sus artefactos en ``datasets/processed/``. Para no sobrescribir los
originales, este script copia ``proyecto_final/`` (sin ``.venv``) a una carpeta temporal, ejecuta
ahí las celdas de código en orden (``display`` → ``print``, gráficos sin ventana) y deja la salida
de texto en ``salidas_cuadernos/<cuaderno>.txt`` dentro de esa copia. No usa nbclient ni nbconvert.

Uso: python scripts/tablas/ejecutar_cuaderno.py 02_causal_dag_and_classical_benchmarks [--hasta N]
"""
import argparse
import contextlib
import io
import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

PF = Path(__file__).resolve().parents[2]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cuaderno")
    ap.add_argument("--hasta", type=int, default=None, help="índice (0-based) de la última celda a ejecutar")
    a = ap.parse_args()
    nb = json.loads((PF / "notebooks" / f"{a.cuaderno}.ipynb").read_text(encoding="utf-8"))
    copia = Path(tempfile.mkdtemp(prefix="cdl_copia_")) / "proyecto_final"
    shutil.copytree(PF, copia, ignore=shutil.ignore_patterns(".venv", "__pycache__", ".ipynb_checkpoints"))
    os.chdir(copia / "notebooks")
    sys.path.insert(0, str(copia))
    import matplotlib
    matplotlib.use("Agg")
    ns = {"display": print, "__name__": "__main__"}
    salida = io.StringIO()
    for i, celda in enumerate(nb["cells"]):
        if a.hasta is not None and i > a.hasta:
            break
        if celda["cell_type"] != "code":
            continue
        codigo = "".join(celda["source"])
        codigo = "\n".join(l for l in codigo.splitlines() if not l.lstrip().startswith(("%", "!")))
        print(f"\n===== celda {i} =====", file=salida)
        with contextlib.redirect_stdout(salida):
            exec(compile(codigo, f"{a.cuaderno}[{i}]", "exec"), ns)
    destino = copia / "salidas_cuadernos" / f"{a.cuaderno}.txt"
    destino.parent.mkdir(exist_ok=True)
    destino.write_text(salida.getvalue(), encoding="utf-8")
    print(f"Salida en {destino} (copia temporal; los artefactos originales no se tocaron)")


if __name__ == "__main__":
    main()
