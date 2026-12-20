"""
proyecto_final.src
==================
Paquete principal de código fuente para el estudio de Causal Deep Learning.
"""

from .data.loader import (
    get_catalog,
    list_available_datasets,
    load_dataset,
    load_country,
    get_labels,
    search_variables
)
from .data.multicausal import (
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
