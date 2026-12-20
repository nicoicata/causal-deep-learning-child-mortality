"""
config.py
=========
Configuración centralizada de rutas y constantes para el proyecto final.
Garantiza que cualquier módulo o notebook acceda a las rutas de datos
de forma robusta, sin importar el directorio de trabajo actual.
"""

from pathlib import Path

# Directorios principales
SRC_DIR = Path(__file__).resolve().parent
PROYECTO_FINAL_DIR = SRC_DIR.parent
PROJECT_ROOT = PROYECTO_FINAL_DIR.parent

# Directorios de datos
DATASETS_DIR = PROYECTO_FINAL_DIR / "datasets"
RAW_DIR = DATASETS_DIR / "raw"
PROCESSED_DIR = DATASETS_DIR / "processed"
METADATA_DIR = DATASETS_DIR / "metadata"

# Archivos de metadatos y catálogos
CATALOG_PATH = METADATA_DIR / "datasets_catalog.csv"
URLS_LIST_PATH = METADATA_DIR / "urlslist_239923.txt"
SURVEYS_METADATA_PATH = METADATA_DIR / "surveys_metadata.json"

# Códigos ISO de los 15 países soportados
KNOWN_COUNTRIES = {
    "BO": "Bolivia",
    "BR": "Brasil",
    "CO": "Colombia",
    "DR": "República Dominicana",
    "EC": "Ecuador",
    "ES": "El Salvador",
    "GU": "Guatemala",
    "GY": "Guyana",
    "HN": "Honduras",
    "HT": "Haití",
    "MX": "México",
    "NC": "Nicaragua",
    "PE": "Perú",
    "PY": "Paraguay",
    "TT": "Trinidad y Tobago"
}
