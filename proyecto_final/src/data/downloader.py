#!/usr/bin/env python3
"""
downloader.py
=============
Script de descarga automatizada para los conjuntos de datos del DHS Program (Demographic and Health Surveys).

Requisito de acceso:
El DHS Program restringe el acceso a microdatos a usuarios registrados. Para descargar los archivos,
debes haber iniciado sesión en https://dhsprogram.com y proporcionar tu cookie de sesión activa.

Uso básico:
    python -m proyecto_final.src.data.downloader --cookie "<TU_COOKIE_DHS> ..."
    python -m proyecto_final.src.data.downloader --cookie-file cookie.txt
    python -m proyecto_final.src.data.downloader --country CO --format stata
"""

import os
import sys
import csv
import argparse
import urllib.request
import zipfile
import time
from pathlib import Path

try:
    from ..config import CATALOG_PATH, RAW_DIR
except (ImportError, ValueError):
    SRC_DIR = Path(__file__).resolve().parent.parent
    CATALOG_PATH = SRC_DIR.parent / "datasets" / "metadata" / "datasets_catalog.csv"
    RAW_DIR = SRC_DIR.parent / "datasets" / "raw"

def load_catalog(catalog_path):
    catalog_path = Path(catalog_path)
    if not catalog_path.exists():
        raise FileNotFoundError(f"No se encontró el catálogo en {catalog_path}")
    with open(catalog_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        return list(reader)

def update_catalog_status(catalog_path, filename_key, new_status):
    entries = load_catalog(catalog_path)
    updated = False
    for row in entries:
        if row.get("filename_flat") == filename_key or row.get("filename_stata") == filename_key:
            row["status"] = new_status
            updated = True
    if updated:
        fieldnames = list(entries[0].keys())
        with open(catalog_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(entries)

def is_valid_zip(file_path):
    file_path = Path(file_path)
    if not file_path.exists() or file_path.stat().st_size < 100:
        return False
    try:
        with zipfile.ZipFile(file_path, "r") as z:
            return z.testzip() is None
    except Exception:
        return False

def download_file(url, output_path, cookie=None):
    output_path = Path(output_path)
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Referer": "https://dhsprogram.com/data/download_manager.cfm"
    }
    if cookie:
        headers["Cookie"] = cookie.strip()

    req = urllib.request.Request(url, headers=headers)
    temp_path = output_path.with_suffix(".tmp")

    try:
        with urllib.request.urlopen(req, timeout=60) as response:
            content_type = response.headers.get("Content-Type", "")
            first_chunk = response.read(1024)

            # Detectar si redirige a login HTML
            if b"<html" in first_chunk.lower() or b"<!doctype" in first_chunk.lower() or "text/html" in content_type.lower():
                return False, "AUTH_REQUIRED: El servidor retornó la página de inicio de sesión. La cookie no fue provista o ha expirado."

            # Verificar cabecera ZIP ('PK\x03\x04')
            if not first_chunk.startswith(b"PK"):
                return False, f"INVALID_FORMAT: El archivo descargado no parece un ZIP válido (Content-Type: {content_type})."

            total_bytes = 0
            with open(temp_path, "wb") as out_f:
                out_f.write(first_chunk)
                total_bytes += len(first_chunk)
                while True:
                    chunk = response.read(65536)
                    if not chunk:
                        break
                    out_f.write(chunk)
                    total_bytes += len(chunk)

        if output_path.exists():
            output_path.unlink()
        temp_path.rename(output_path)

        if not is_valid_zip(output_path):
            return False, "CORRUPT_ZIP: El archivo descargado falló la verificación de integridad ZIP."

        return True, f"OK ({total_bytes / (1024*1024):.2f} MB)"

    except Exception as e:
        if temp_path.exists():
            try:
                temp_path.unlink()
            except Exception:
                pass
        return False, str(e)

def main():
    parser = argparse.ArgumentParser(description="Descargador oficial de datasets del DHS Program para proyecto_final.")
    parser.add_argument("--cookie", type=str, help="Cadena de cookies de sesión activa de DHS Program")
    parser.add_argument("--cookie-file", type=str, help="Ruta a un archivo de texto con la cookie")
    parser.add_argument("--format", choices=["stata", "flat"], default="stata", help="Formato deseado: 'stata' (.dta) o 'flat' (.dat)")
    parser.add_argument("--country", type=str, help="Filtrar por país (códigos ISO separados por coma, ej: CO,PE,BO)")
    parser.add_argument("--recode", choices=["BR", "KR", "all"], default="all", help="Filtrar por tipo de recodificación: BR (Births), KR (Children), o all")
    parser.add_argument("--output-dir", default=str(RAW_DIR), help="Carpeta de destino para los archivos ZIP")
    parser.add_argument("--dry-run", action="store_true", help="Listar archivos a descargar sin descargarlos")

    args = parser.parse_args()

    cookie = args.cookie
    if not cookie and args.cookie_file and os.path.exists(args.cookie_file):
        with open(args.cookie_file, "r", encoding="utf-8") as f:
            cookie = f.read().strip()
    elif not cookie:
        cookie = os.environ.get("DHS_COOKIE")

    catalog = load_catalog(CATALOG_PATH)

    filtered = catalog
    if args.country:
        ctrys = [c.strip().upper() for c in args.country.split(",")]
        filtered = [row for row in filtered if row["country_code"] in ctrys]
    if args.recode != "all":
        filtered = [row for row in filtered if row["recode_type"] == args.recode]

    output_dir = Path(args.output_dir)

    print(f"============================================================")
    print(f" DHS Program Dataset Downloader")
    print(f" Total a procesar: {len(filtered)} datasets")
    print(f" Formato seleccionado: {args.format.upper()} ({'Stata .dta' if args.format == 'stata' else 'Flat .dat'})")
    print(f" Directorio de salida: {output_dir}")
    print(f" Autenticación: {'Cookie configurada' if cookie else 'SIN COOKIE (requiere sesión DHS)'}")
    print(f"============================================================")

    if args.dry_run:
        for idx, row in enumerate(filtered, 1):
            fn = row["filename_stata"] if args.format == "stata" else row["filename_flat"]
            print(f"[{idx}/{len(filtered)}] {row['country_code']} ({row['country_name']}) - {row['survey_year']} {row['recode_type']}: {fn}")
        return

    if not cookie:
        print("\n[AVISO IMPORTANTE DE ACCESO]")
        print("Para descargar los datos directamente vía HTTP necesitas tu cookie de sesión de dhsprogram.com.")
        print("1. Inicia sesión en https://dhsprogram.com en tu navegador.")
        print("2. Abre las herramientas de desarrollador (F12) -> pestaña Network (Red).")
        print("3. Haz clic en cualquier enlace de DHS y copia el valor de la cabecera 'Cookie'.")
        print("4. Ejecuta: python -m proyecto_final.src.data.downloader --cookie \"TU_COOKIE_AQUI\"")
        print("\nAlternativamente, si descargas los .zip con un gestor en tu navegador (Chrono/DownThemAll),")
        print("ejecuta 'python -m proyecto_final.src.data.organizer --source TU_CARPETA_DOWNLOADS' para organizarlos automáticamente.")
        sys.exit(1)

    success_count = 0
    fail_count = 0

    for idx, row in enumerate(filtered, 1):
        ctry = row["country_code"]
        fn = row["filename_stata"] if args.format == "stata" else row["filename_flat"]
        url = row["url_stata"] if args.format == "stata" else row["url_flat"]

        ctry_dir = output_dir / ctry
        ctry_dir.mkdir(parents=True, exist_ok=True)
        dest_path = ctry_dir / fn

        if is_valid_zip(dest_path):
            print(f"[{idx}/{len(filtered)}] Ya existe y es válido: {ctry}/{fn}")
            update_catalog_status(CATALOG_PATH, fn, "Downloaded")
            success_count += 1
            continue

        print(f"[{idx}/{len(filtered)}] Descargando {ctry}/{fn}...", end="", flush=True)
        success, msg = download_file(url, dest_path, cookie)

        if success:
            print(f" -> {msg}")
            update_catalog_status(CATALOG_PATH, fn, "Downloaded")
            success_count += 1
        else:
            print(f" -> ERROR: {msg}")
            fail_count += 1
            if "AUTH_REQUIRED" in msg:
                print("\n[!] La cookie ha expirado o no es válida. Deteniendo descargas.")
                break

        time.sleep(0.5)

    print(f"\nResumen final: {success_count} descargados exitosamente, {fail_count} fallidos.")

if __name__ == "__main__":
    main()
