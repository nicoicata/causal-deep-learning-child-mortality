"""Tabla 5.6 de la tesis: efecto total y sensibilidades de educación y alfabetización maternas (B2)."""
from _base import csv, guardar

t = csv("B2", "efecto_total_educacion_alfabetizacion.csv")
guardar(t, "tabla_5_6_efecto_total")
