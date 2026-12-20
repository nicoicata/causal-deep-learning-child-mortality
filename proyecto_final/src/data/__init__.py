"""
proyecto_final.src.data
=======================
Módulos de gestión, descarga, procesamiento y carga de datasets DHS.
"""

from .loader import (
    get_catalog,
    list_available_datasets,
    load_dataset,
    load_country,
    get_labels,
    search_variables
)
from .multicausal import (
    build_multicausal_cohort,
    generate_and_save_multicausal_dataset,
    MOSLEY_CHEN_CATEGORIES
)

__all__ = [
    "get_catalog",
    "list_available_datasets",
    "load_dataset",
    "load_country",
    "get_labels",
    "search_variables",
    "build_multicausal_cohort",
    "generate_and_save_multicausal_dataset",
    "MOSLEY_CHEN_CATEGORIES"
]
