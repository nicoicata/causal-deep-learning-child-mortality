#!/usr/bin/env python3
"""
loader.py
=========
Módulo para cargar directamente los conjuntos de datos del DHS Program en Pandas.

Uso rápido en notebooks o scripts:
---------------------------------
    from proyecto_final.src.data.loader import (
        get_catalog,
        load_dataset,
        load_country,
        get_labels,
        search_variables
    )

    # 1. Explorar catálogo de datasets disponibles
    catalog = get_catalog()
    print(catalog.head())

    # 2. Cargar Bolivia 1989 Births Recode (BR) directamente como DataFrame de Pandas
    df = load_dataset(country="BO", year=1989, recode="BR")
    print(df.shape)

    # 3. Consultar las etiquetas y descripciones de las 517 variables
    labels = get_labels(country="BO", name="BOBR01")
    print(labels["variable_labels"]["b4"])  # 'sex of child'

    # 4. Buscar variables por palabra clave (ej: peso, educación, mortalidad)
    vars_found = search_variables("weight", country="BO", name="BOBR01")
    for var, desc in vars_found.items():
        print(f"{var}: {desc}")
"""

import os
import json
from pathlib import Path
import pandas as pd

# Importar configuración de rutas centralizadas
try:
    from ..config import CATALOG_PATH, PROCESSED_DIR
except (ImportError, ValueError):
    # Fallback si se ejecuta de forma aislada
    SRC_DIR = Path(__file__).resolve().parent.parent
    CATALOG_PATH = SRC_DIR.parent / "datasets" / "metadata" / "datasets_catalog.csv"
    PROCESSED_DIR = SRC_DIR.parent / "datasets" / "processed"

def get_catalog(country=None, year=None, recode=None, processed_only=False):
    """
    Retorna el catálogo de encuestas DHS como un DataFrame de Pandas.
    
    Parámetros:
        country (str): Código de país de 2 letras (ej: 'CO', 'PE', 'BO').
        year (int o str): Año de la encuesta (ej: 2015 o '2015').
        recode (str): 'BR' (Births Recode) o 'KR' (Children's Recode).
        processed_only (bool): Si True, muestra solo datasets ya descargados y procesados.
    """
    catalog_file = Path(CATALOG_PATH)
    if not catalog_file.exists():
        raise FileNotFoundError(f"Catálogo no encontrado en {catalog_file}")

    df = pd.read_csv(catalog_file)

    if country:
        df = df[df["country_code"].str.upper() == country.strip().upper()]
    if year:
        df = df[df["survey_year"].astype(str) == str(year).strip()]
    if recode:
        df = df[df["recode_type"].str.upper() == recode.strip().upper()]
    if processed_only:
        df = df[df["status"].str.startswith("Processed")]

    return df.reset_index(drop=True)

def list_available_datasets(country=None):
    """Retorna una lista de nombres de datasets procesados y listos en disco."""
    available = []
    processed_path = Path(PROCESSED_DIR)
    if not processed_path.exists():
        return available

    countries = [country.upper()] if country else [d.name for d in processed_path.iterdir() if d.is_dir()]
    for ctry in countries:
        ctry_dir = processed_path / ctry
        if ctry_dir.is_dir():
            for f in ctry_dir.iterdir():
                if f.suffix.lower() == ".parquet":
                    available.append({
                        "country": ctry,
                        "name": f.stem,
                        "file": f.name,
                        "path": str(f)
                    })
    return available

def load_dataset(country, name=None, year=None, phase=None, recode="BR", apply_labels=False):
    """
    Carga un conjunto de datos en un DataFrame de Pandas de forma inmediata.
    
    Parámetros:
        country (str): Código ISO de 2 letras (ej: 'BO', 'CO', 'PE').
        name (str, opcional): Nombre canónico del dataset (ej: 'BOBR01').
        year (int o str, opcional): Año de la encuesta (ej: 1989).
        phase (str, opcional): Fase/versión de la encuesta (ej: '01', '72').
        recode (str): 'BR' (Births Recode) o 'KR' (Children's Recode). Por defecto 'BR'.
        apply_labels (bool): Si True, reemplaza los códigos numéricos de categorías
                             por sus etiquetas descriptivas usando el diccionario de valores.
                             
    Retorna:
        pd.DataFrame
    """
    country = country.strip().upper()
    ctry_dir = Path(PROCESSED_DIR) / country

    if not ctry_dir.exists():
        raise FileNotFoundError(
            f"No se encontró la carpeta procesada para el país '{country}' en {ctry_dir}.\n"
            f"Verifica si los datos ya fueron descargados y organizados con organizer.py."
        )

    # Determinar el nombre del archivo
    target_canonical = None
    if name:
        target_canonical = name.strip().upper()
    else:
        # Buscar en el catálogo
        cat = get_catalog(country=country, year=year, recode=recode)
        if phase:
            cat = cat[cat["phase_release"].astype(str) == str(phase).strip()]

        if len(cat) == 0:
            # Si no encontró en catálogo con filtros exactos, buscar por prefijo en el directorio
            prefix = f"{country}{recode.upper()}"
            candidates = [f.stem for f in ctry_dir.glob("*.parquet") if f.stem.startswith(prefix)]
            if candidates:
                target_canonical = candidates[0]
            else:
                raise ValueError(f"No se encontró ningún dataset que coincida con country={country}, year={year}, recode={recode}.")
        else:
            row = cat.iloc[0]
            target_canonical = f"{country}{recode.upper()}{row['phase_release']}"

    # Buscar archivo Parquet o DTA
    parquet_path = ctry_dir / f"{target_canonical}.parquet"
    dta_path = ctry_dir / f"{target_canonical}FL.dta"

    if parquet_path.exists():
        df = pd.read_parquet(parquet_path, engine="pyarrow")
    elif dta_path.exists():
        df = pd.read_stata(dta_path, convert_categoricals=False)
    else:
        # Buscar coincidencias parciales en el directorio
        matches = [f for f in ctry_dir.glob("*.parquet") if f.stem.upper().startswith(target_canonical[:6])]
        if matches:
            df = pd.read_parquet(matches[0], engine="pyarrow")
            target_canonical = matches[0].stem
        else:
            raise FileNotFoundError(
                f"El dataset {target_canonical} aún no ha sido procesado.\n"
                f"Archivos disponibles en {ctry_dir}: {[f.name for f in ctry_dir.iterdir()]}"
            )

    if apply_labels:
        labels = get_labels(country, target_canonical)
        val_labels = labels.get("value_labels", {})
        for col, mapping in val_labels.items():
            if col in df.columns and mapping:
                try:
                    typed_mapping = {float(k): v for k, v in mapping.items()}
                    df[col] = df[col].map(typed_mapping).fillna(df[col])
                except Exception:
                    df[col] = df[col].astype(str).map(mapping).fillna(df[col])

    return df

def get_labels(country, name):
    """
    Retorna el diccionario de etiquetas de variables y categorías para un dataset.
    
    Retorna:
        dict con llaves 'variable_labels' y 'value_labels'.
    """
    country = country.strip().upper()
    name = name.strip().upper()
    ctry_dir = Path(PROCESSED_DIR) / country
    labels_path = ctry_dir / f"{name}_labels.json"

    if not labels_path.exists():
        cands = list(ctry_dir.glob(f"{name[:6]}*_labels.json"))
        if cands:
            labels_path = cands[0]
        else:
            return {"variable_labels": {}, "value_labels": {}}

    with open(labels_path, "r", encoding="utf-8") as f:
        return json.load(f)

def search_variables(query, country, name):
    """
    Busca variables por palabra clave en su nombre o etiqueta descriptiva.
    
    Ejemplo:
        search_variables("mortalidad", "BO", "BOBR01")
        search_variables("weight", "BO", "BOBR01")
    """
    labels = get_labels(country, name)
    var_labels = labels.get("variable_labels", {})
    query_lower = query.lower()

    results = {}
    for var, desc in var_labels.items():
        if query_lower in var.lower() or query_lower in desc.lower():
            results[var] = desc
    return results

def load_country(country, recode=None, apply_labels=False):
    """
    Carga todos los datasets disponibles para un país en un diccionario de DataFrames.
    
    Retorna:
        dict: { 'BOBR01': pd.DataFrame, ... }
    """
    country = country.strip().upper()
    available = list_available_datasets(country)
    datasets = {}

    for item in available:
        ds_name = item["name"]
        if recode and recode.upper() not in ds_name:
            continue
        df = load_dataset(country, name=ds_name, apply_labels=apply_labels)
        datasets[ds_name] = df

    return datasets
