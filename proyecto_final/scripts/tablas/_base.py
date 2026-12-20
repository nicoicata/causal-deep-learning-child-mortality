"""Utilidades de los scripts por tabla y figura (B16).

Cada tabla regional se arma desde ``resultados_bloque_B/`` (tablas agregadas versionadas). Si el CSV
que necesita no existe, se genera ejecutando el script de la corrección que lo produce. Las figuras y
tablas impresas se escriben en ``salidas_tablas/`` (ignorada por git).
"""
import subprocess
import sys
from pathlib import Path

PF = Path(__file__).resolve().parents[1].parent
RAIZ = PF.parent
RES = RAIZ / "resultados_bloque_B"
SALIDA = RAIZ / "salidas_tablas"
sys.path.insert(0, str(PF))

PRODUCTOR = {
    "B2": "b2_efecto_total.py", "B3": "b3_victora.py", "B4": "b4_diferencias.py", "B5": "b5_un_hijo_por_madre.py",
    "B6": "b6_robustez.py", "B7": "b7_agua_inodoro.py", "B12": "b12_tarnet_10_semillas.py",
    "B13": "b13_cevae_pyro.py", "B14": "b14_semisintetico.py", "B17": "b17_heterogeneidad_pais.py",
    "B18": "b18_bolivia_cate_semillas.py", "B19": "b19_cobertura_soporte.py",
}
# Archivos cuyo productor no es el script principal de la corrección.
PRODUCTOR_ARCHIVO = {
    "cevae_resumen_B13.csv": "b13_cevae_por_intervencion.py",
    "cevae_pyro_resumen_B13.csv": "b13_cevae_pyro.py",
    "semisintetico_resumen_4_escenarios_B14.csv": "b14_cevae_pyro.py",
    "criterio_C3_wls_corregido_B12.csv": "b12_c3_wls_corregido.py",
}


def csv(correccion: str, nombre: str):
    import pandas as pd
    ruta = RES / correccion / nombre
    if not ruta.exists():
        script = PRODUCTOR_ARCHIVO.get(nombre, PRODUCTOR[correccion])
        print(f"[{ruta.name} no existe: se ejecuta {script}]")
        subprocess.run([sys.executable, str(PF / "scripts" / "bloque_b" / script)], check=True, cwd=PF)
    return pd.read_csv(ruta)


def guardar(df, nombre: str):
    SALIDA.mkdir(exist_ok=True)
    df.to_csv(SALIDA / f"{nombre}.csv", index=False, float_format="%.2f")
    print(df.to_string(index=False))
    print(f"\n-> {SALIDA / (nombre + '.csv')}")


def cuaderno(nombre: str, nota: str):
    """Tablas y figuras que salen de los cuadernos 01-07 (no modificados por el Bloque B)."""
    print(nota)
    subprocess.run([sys.executable, str(Path(__file__).with_name("ejecutar_cuaderno.py")), nombre], check=True, cwd=PF)
