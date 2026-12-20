"""
Carga de la megacohorte regional para el Bloque B.

``cargar_megacohorte_extendida`` reconstruye la cohorte país por país con la función original
``build_multicausal_cohort`` (sin modificarla), verifica que las 47 columnas originales son
idénticas al parquet guardado ``multicausal_latin_america_highdim.parquet`` y añade columnas
nuevas tomadas del registro BR crudo, alineadas por índice:

- ``child_birth_year``: año de nacimiento del niño (b2, 1900 + dos dígitos). Control base (B2, B3).
- ``mother_id``: país + caseid. Identifica a la madre (B5).
- ``birth_cmc``: fecha de nacimiento en CMC (b3), para elegir el nacimiento más reciente (B5).
- ``v113_raw``, ``v116_raw``: códigos originales de agua e inodoro (B7).
- ``falta_<variable>``: 1 si la fuente DHS era NaN y la cohorte original la convirtió en 0 (B11).
  En ``falta_partner_edu_secondary`` cuenta también el código 8 («no sabe») de v701 (B20).
- ``v701_raw``, ``partner_edu_secondary_v2`` (B20): la cohorte original codifica
  ``partner_edu_secondary = (v701 >= 2)``, con lo que el código 8 («no sabe») queda como «secundaria o
  más». La versión v2 vale 1 solo para v701 ∈ {2, 3}; el 8 y el NaN quedan en 0 y se señalan con
  ``falta_partner_edu_secondary`` (método del indicador de faltante, como en B11).
- ``m1_raw`` (B21): código original de la antitetánica. La cohorte original deja el 8 («no sabe») como
  0 en ``tetanus_prenatal``; ``scripts/bloque_b/b21_antitetanica_no_sabe.py`` mide la sensibilidad.
- ``country_cluster``: conglomerado único país_v001 (los v001 se repiten entre países).
- ``optimal_birth_spacing``, ``is_multiparous``: construidos igual que en el cuaderno 05.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import PROCESSED_DIR
from ..data.multicausal import build_multicausal_cohort

PAISES = ["BO", "CO", "PE", "BR", "DR", "GU"]  # orden de concatenación de la megacohorte original

FUENTES_CERO = {
    "water_piped": "v113",
    "toilet_flush": "v116",
    "has_bicycle": "v123",
    "has_motorcycle": "v124",
    "has_car": "v125",
    "has_tractor": "v126",
    "watches_tv_weekly": "v110",
    "listens_radio_daily": "v111",
    "treatment_maternal_edu": "v106",
    "maternal_literacy": "v108",
    "partner_edu_secondary": "v701",
    "partner_agricultural": "v705",
    "mother_currently_working": "v714",
}
"""Variables de la cohorte cuyos NaN de origen se convierten en 0 en multicausal.py (B1, sección 4)."""

PAREJA_SECUNDARIA_O_MAS = {2, 3}  # v701: 0 sin educación, 1 primaria, 2 secundaria, 3 superior
PAREJA_NO_SABE = {8}              # v701 = 8 «don't know» en los seis BR (.frq); multicausal.py lo cuenta como 1


def _extension_pais(raw: pd.DataFrame, idx: pd.Index, pais: str) -> pd.DataFrame:
    d = raw.loc[idx]
    ext = pd.DataFrame(index=idx)
    b2 = d["b2"].astype(int)
    ext["child_birth_year"] = (b2 + 1900).where(b2 < 100, b2)
    ext["mother_id"] = pais + "_" + d["caseid"].astype(str).str.strip()
    ext["birth_cmc"] = d["b3"].astype(int)
    ext["v113_raw"] = d["v113"]
    ext["v116_raw"] = d["v116"]
    for var, fuente in FUENTES_CERO.items():
        ext[f"falta_{var}"] = d[fuente].isna().astype(int)
    # B20: educación de la pareja sin el «no sabe» (v701 = 8) contado como secundaria
    ext["v701_raw"] = d["v701"]
    ext["partner_edu_secondary_v2"] = d["v701"].isin(PAREJA_SECUNDARIA_O_MAS).astype(int)
    ext["falta_partner_edu_secondary"] = (d["v701"].isna() | d["v701"].isin(PAREJA_NO_SABE)).astype(int)
    # B21: código original de la antitetánica (m1 = 8 «no sabe» queda como 0 en tetanus_prenatal)
    ext["m1_raw"] = d["m1"]
    return ext


# ---------------------------------------------------------------------------------------------
# B7: armonización de agua (v113) e inodoro (v116) con los códigos originales de cada país
# ---------------------------------------------------------------------------------------------
AGUA_RED_V2 = {  # agua por red pública en la vivienda o el predio (excluye pila o llave pública)
    "BO": {1},        # 1 red pública (acueducto); la pila pública tiene su propio código (4)
    "CO": {1},        # 1 red pública; pila pública = 4
    "GU": {1},        # 1 red pública; pila pública = 4
    "BR": {1, 2},     # 1 encanada en la cocina, 2 encanada en el patio (quintal); torneira pública = 4
    "PE": {1, 2},     # 1 red pública en la vivienda, 2 red pública fuera de la vivienda; pilón = 3
    "DR": {1, 2},     # 1 red pública dentro, 2 red pública fuera (no hay código propio de llave pública)
}
AGUA_NO_SABE = {"BR": {9}}

INODORO_V2 = {  # inodoro con descarga (a alcantarillado o pozo séptico)
    "BO": {1, 2}, "CO": {1, 2}, "GU": {1, 2},
    "BR": {1, 2},     # rede de esgoto, fossa séptica
    "DR": {1, 2},     # inodoro individual, inodoro colectivo
    "PE": {1},        # 1 inodoro; 2 = «botadero», que la codificación original contaba como inodoro
}
INODORO_NO_SABE = {"BR": {8}}


def recodificar_agua_inodoro_v2(df: pd.DataFrame, rd_fuera_como_red: bool = True) -> pd.DataFrame:
    """Devuelve ``water_piped_v2`` y ``toilet_flush_v2`` armonizadas país por país (B7).

    Los códigos «no sabe» y los NaN de origen quedan como faltantes (NaN), no como 0.
    ``rd_fuera_como_red=False`` es la sensibilidad que excluye «red pública fuera» de República
    Dominicana (código 2), porque ahí no existe un código separado para la llave pública.
    """
    out = pd.DataFrame(index=df.index)
    agua = pd.Series(np.nan, index=df.index)
    inod = pd.Series(np.nan, index=df.index)
    for pais in PAISES:
        m = df["country_code"] == pais
        cod_a = set(AGUA_RED_V2[pais])
        if pais == "DR" and not rd_fuera_como_red:
            cod_a = {1}
        va, vi = df.loc[m, "v113_raw"], df.loc[m, "v116_raw"]
        agua.loc[m] = np.where(va.isna() | va.isin(AGUA_NO_SABE.get(pais, set())), np.nan,
                               va.isin(cod_a).astype(float))
        inod.loc[m] = np.where(vi.isna() | vi.isin(INODORO_NO_SABE.get(pais, set())), np.nan,
                               vi.isin(INODORO_V2[pais]).astype(float))
    out["water_piped_v2"] = agua
    out["toilet_flush_v2"] = inod
    return out


def cargar_megacohorte_extendida(verificar: bool = True) -> pd.DataFrame:
    """Megacohorte original (47 columnas, mismo orden de filas) más las columnas nuevas.

    Si la variable de entorno ``CDL_DATOS_DIR`` está definida (B16), los BR se leen desde esa carpeta
    (por ejemplo, datos sintéticos de ``src/bloque_b/sinteticos.py``) y no se verifica contra la
    megacohorte guardada.
    """
    import os
    from pathlib import Path
    base = Path(os.environ["CDL_DATOS_DIR"]) if os.environ.get("CDL_DATOS_DIR") else PROCESSED_DIR
    if base != PROCESSED_DIR:
        verificar = False
    partes, extensiones = [], []
    for pais in PAISES:
        raw = pd.read_parquet(base / pais / f"{pais}BR01.parquet")
        cohorte, _ = build_multicausal_cohort(raw, None, country_code=pais)
        cohorte["country_code"] = pais
        cohorte["country_region"] = pais + "_" + cohorte["region"].astype(str)
        partes.append(cohorte)
        extensiones.append(_extension_pais(raw, cohorte.index, pais))

    df = pd.concat(partes, ignore_index=True)
    if verificar:
        guardada = pd.read_parquet(PROCESSED_DIR / "multicausal_latin_america_highdim.parquet")
        if not (df.shape == guardada.shape and list(df.columns) == list(guardada.columns)
                and df.equals(guardada)):
            raise AssertionError("La cohorte reconstruida no coincide con el parquet regional guardado.")

    ext = pd.concat(extensiones, ignore_index=True)
    df = pd.concat([df, ext], axis=1)
    df["country_cluster"] = df["country_code"] + "_" + df["cluster_id"].astype(str)
    df["optimal_birth_spacing"] = (1 - df["short_birth_interval"]).astype(int)
    df["is_multiparous"] = (df["birth_order"] > 1).astype(int)
    return df
