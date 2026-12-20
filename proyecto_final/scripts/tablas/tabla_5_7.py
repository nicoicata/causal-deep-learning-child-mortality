"""Tabla 5.7 (PDF p. 96): sensibilidad perinatal a datos ausentes (excluir / imputar 0 / imputar 1), B3."""
from _base import csv, guardar

guardar(csv("B3", "cotas_faltantes_perinatales_B3.csv"), "tabla_5_7")
