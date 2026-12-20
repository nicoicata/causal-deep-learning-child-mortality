#!/usr/bin/env python3
"""
organizer.py
============
Procesa, descomprime y convierte datasets del DHS Program para uso óptimo en Pandas.

Funcionalidades:
1. Ingesta automática: Escanea 'raw/' o una carpeta externa (ej: Downloads) buscando zips del DHS.
2. Descompresión estructurada: Organiza los archivos por país en 'processed/<COUNTRY>/'.
3. Conversión a Apache Parquet: Convierte archivos Stata (.dta) o planos (.dat + .dct) a .parquet.
   - Reduce el espacio en disco en más de un 80%.
   - La lectura en Pandas pasa de varios segundos a menos de 100 ms.
   - Preserva diccionarios de variables y etiquetas de valores en archivos JSON adjuntos.
4. Actualización del catálogo: Marca los datasets procesados en 'metadata/datasets_catalog.csv'.

Uso:
    python -m proyecto_final.src.data.organizer
    python -m proyecto_final.src.data.organizer --source <USER_HOME>/Downloads
    python -m proyecto_final.src.data.organizer --country BO
"""

import os
import sys
import re
import csv
import json
import shutil
import zipfile
import argparse
from pathlib import Path
import pandas as pd

try:
    from ..config import CATALOG_PATH, RAW_DIR, PROCESSED_DIR, KNOWN_COUNTRIES
except (ImportError, ValueError):
    SRC_DIR = Path(__file__).resolve().parent.parent
    CATALOG_PATH = SRC_DIR.parent / "datasets" / "metadata" / "datasets_catalog.csv"
    RAW_DIR = SRC_DIR.parent / "datasets" / "raw"
    PROCESSED_DIR = SRC_DIR.parent / "datasets" / "processed"
    KNOWN_COUNTRIES = {
        "BO": "Bolivia", "BR": "Brasil", "CO": "Colombia", "DR": "República Dominicana",
        "EC": "Ecuador", "ES": "El Salvador", "GU": "Guatemala", "GY": "Guyana",
        "HN": "Honduras", "HT": "Haití", "MX": "México", "NC": "Nicaragua",
        "PE": "Perú", "PY": "Paraguay", "TT": "Trinidad y Tobago"
    }

def parse_stata_dct(dct_path):
    """Parsea un archivo de diccionario Stata (.dct) para extraer colspecs, nombres y etiquetas."""
    colspecs = []
    names = []
    labels = {}
    
    with open(dct_path, "r", encoding="latin-1", errors="ignore") as f:
        lines = f.readlines()
        
    pattern = re.compile(r'^\s*_column\((\d+)\)\s+([a-zA-Z0-9_]+)\s+([a-zA-Z0-9_]+)\s*:\s*([a-zA-Z0-9_]+)?\s*"(.*)"\s*$')
    pattern_simple = re.compile(r'^\s*_column\((\d+)\)\s+([a-zA-Z0-9_]+)\s+([a-zA-Z0-9_]+)\s*"(.*)"\s*$')
    pattern_no_label = re.compile(r'^\s*_column\((\d+)\)\s+([a-zA-Z0-9_]+)\s+([a-zA-Z0-9_]+)\s*$')

    cols = []
    for line in lines:
        line = line.strip()
        m = pattern.match(line)
        if m:
            cols.append((int(m.group(1)), m.group(2), m.group(3), m.group(5)))
            continue
        m2 = pattern_simple.match(line)
        if m2:
            cols.append((int(m2.group(1)), m2.group(2), m2.group(3), m2.group(4)))
            continue
        m3 = pattern_no_label.match(line)
        if m3:
            cols.append((int(m3.group(1)), m3.group(2), m3.group(3), ""))

    for i in range(len(cols)):
        start = cols[i][0] - 1
        name = cols[i][2]
        lbl = cols[i][3]
        if i + 1 < len(cols):
            end = cols[i + 1][0] - 1
        else:
            t = cols[i][1]
            width_m = re.search(r'\d+', t)
            width = int(width_m.group(0)) if width_m else 10
            end = start + width
        colspecs.append((start, end))
        names.append(name)
        if lbl:
            labels[name] = lbl

    return colspecs, names, labels

def process_dta_file(dta_path, output_parquet_path, labels_path):
    """Lee un archivo .dta con Pandas, extrae etiquetas y lo guarda en Parquet."""
    print(f"    Leyendo Stata .dta con Pandas...")
    with pd.io.stata.StataReader(dta_path) as reader:
        var_labels = reader.variable_labels()
        val_labels = reader.value_labels()

    df = pd.read_stata(dta_path, convert_categoricals=False)

    metadata = {
        "variable_labels": var_labels,
        "value_labels": {k: {str(vk): str(vv) for vk, vv in v.items()} for k, v in val_labels.items()}
    }
    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    df.to_parquet(output_parquet_path, engine="pyarrow", index=False, compression="snappy")
    return len(df), len(df.columns)

def process_flat_file(dat_path, dct_path, output_parquet_path, labels_path):
    """Lee un archivo .DAT de ancho fijo usando el diccionario .DCT y guarda en Parquet."""
    colspecs, names, var_labels = parse_stata_dct(dct_path)
    if not colspecs or not names:
        raise ValueError(f"No se pudieron extraer columnas del diccionario {dct_path}")

    print(f"    Leyendo .DAT ({len(names)} columnas)...")
    df = pd.read_fwf(dat_path, colspecs=colspecs, names=names, encoding="latin-1")

    metadata = {
        "variable_labels": var_labels,
        "value_labels": {}
    }
    with open(labels_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)

    df.to_parquet(output_parquet_path, engine="pyarrow", index=False, compression="snappy")
    return len(df), len(df.columns)

def update_catalog_entry(filename_base, rows_count, cols_count):
    catalog_path = Path(CATALOG_PATH)
    if not catalog_path.exists():
        return
    with open(catalog_path, "r", encoding="utf-8") as f:
        entries = list(csv.DictReader(f))
    
    updated = False
    for row in entries:
        fb = filename_base.upper()
        if (row.get("filename_flat", "").upper().startswith(fb[:6]) or 
            row.get("filename_stata", "").upper().startswith(fb[:6])):
            row["status"] = f"Processed ({rows_count:,} filas, {cols_count} cols)"
            updated = True
            
    if updated:
        fieldnames = list(entries[0].keys())
        with open(catalog_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(entries)

def process_single_zip(zip_path, ctry_code, processed_dir):
    """Descomprime y procesa un archivo ZIP individual."""
    zip_path = Path(zip_path)
    processed_dir = Path(processed_dir)
    base_name = zip_path.stem
    target_dir = processed_dir / ctry_code
    target_dir.mkdir(parents=True, exist_ok=True)

    extract_tmp = target_dir / f"_tmp_{base_name}"
    extract_tmp.mkdir(parents=True, exist_ok=True)

    try:
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(extract_tmp)

        extracted_files = list(extract_tmp.iterdir())
        dta_files = [f for f in extracted_files if f.suffix.lower() == ".dta"]
        dat_files = [f for f in extracted_files if f.suffix.lower() == ".dat"]
        dct_files = [f for f in extracted_files if f.suffix.lower() == ".dct"]

        canonical_name = base_name[:6]
        out_parquet = target_dir / f"{canonical_name}.parquet"
        out_labels = target_dir / f"{canonical_name}_labels.json"

        if dta_files:
            dest_dta = target_dir / dta_files[0].name
            shutil.copy2(dta_files[0], dest_dta)
            rows, cols = process_dta_file(dta_files[0], out_parquet, out_labels)
        elif dat_files and dct_files:
            rows, cols = process_flat_file(dat_files[0], dct_files[0], out_parquet, out_labels)
        else:
            print(f"    [!] No se encontraron archivos .dta ni .dat/.dct en {zip_path}")
            return False

        for f in extracted_files:
            if f.suffix.lower() in [".map", ".frq", ".frw", ".doc"]:
                shutil.copy2(f, target_dir / f.name)

        update_catalog_entry(canonical_name, rows, cols)
        size_mb = out_parquet.stat().st_size / (1024 * 1024)
        print(f"    [OK] Generado {canonical_name}.parquet ({rows:,} filas x {cols} columnas | {size_mb:.2f} MB)")
        return True

    finally:
        if extract_tmp.exists():
            shutil.rmtree(extract_tmp, ignore_errors=True)

def ingest_from_external_dir(source_dir, raw_dir):
    """Busca zips del DHS en una carpeta externa (ej: Downloads) y los copia a raw/<Country>/."""
    source_dir = Path(source_dir)
    raw_dir = Path(raw_dir)
    if not source_dir.exists():
        print(f"[!] La carpeta de origen {source_dir} no existe.")
        return 0

    copied = 0
    pattern = re.compile(r"^([A-Z]{2})([A-Z]{2})([A-Z0-9]{2})(FL|DT)\.zip$", re.IGNORECASE)
    for fpath in source_dir.iterdir():
        if fpath.is_file():
            m = pattern.match(fpath.name)
            if m:
                ctry = m.group(1).upper()
                if ctry in KNOWN_COUNTRIES:
                    dest_dir = raw_dir / ctry
                    dest_dir.mkdir(parents=True, exist_ok=True)
                    dest_path = dest_dir / fpath.name
                    if not dest_path.exists() or dest_path.stat().st_size != fpath.stat().st_size:
                        print(f"Ingestando desde {source_dir}: {fpath.name} -> raw/{ctry}/{fpath.name}")
                        shutil.copy2(fpath, dest_path)
                        copied += 1
    return copied

def main():
    parser = argparse.ArgumentParser(description="Organiza y convierte datasets DHS a formato Parquet para Pandas.")
    parser.add_argument("--source", type=str, help="Carpeta externa de donde importar zips (ej: <USER_HOME>/Downloads)")
    parser.add_argument("--raw-dir", default=str(RAW_DIR), help="Directorio con archivos ZIP raw")
    parser.add_argument("--processed-dir", default=str(PROCESSED_DIR), help="Directorio de salida para datos procesados")
    parser.add_argument("--country", type=str, help="Procesar solo un país específico (ej: BO, CO, PE)")

    args = parser.parse_args()
    raw_path = Path(args.raw_dir)
    processed_path = Path(args.processed_dir)

    print("============================================================")
    print(" DHS Program Dataset Organizer & Converter for Pandas")
    print(f" Raw Directory:      {raw_path}")
    print(f" Processed Output:   {processed_path}")
    print("============================================================")

    if args.source:
        ingested = ingest_from_external_dir(args.source, raw_path)
        print(f"Ingesta completada: {ingested} archivos importados a raw/.")

    target_ctrys = [c.strip().upper() for c in args.country.split(",")] if args.country else set(KNOWN_COUNTRIES.keys())

    total_processed = 0
    for root, dirs, files in os.walk(raw_path):
        for f in files:
            if f.lower().endswith(".zip"):
                zip_path = Path(root) / f
                ctry = f[:2].upper()
                if ctry not in target_ctrys:
                    continue
                print(f"\nProcesando {ctry}/{f}...")
                success = process_single_zip(zip_path, ctry, processed_path)
                if success:
                    total_processed += 1

    print(f"\n============================================================")
    print(f"Finalizado: {total_processed} dataset(s) organizados y listos para Pandas.")
    print(f"============================================================")

if __name__ == "__main__":
    main()
