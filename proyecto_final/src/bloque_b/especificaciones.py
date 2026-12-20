"""
Conjuntos de ajuste del WLS por intervención (B2, B3).

Dos especificaciones configurables:

- ``ajuste="original"``: reproduce exactamente el cuaderno 05 (celda 5, Tabla 5.2): el mismo conjunto
  para las 8 intervenciones, ``C(childhood_residence) + C(country_region)`` y errores agrupados por
  ``cluster_id`` (v001 sin prefijo de país, tal como lo hace el código vigente).
- ``ajuste="victora"``: un conjunto por intervención según el enfoque jerárquico de Victora et al.
  (1997): cada intervención se ajusta solo por las variables de los niveles anteriores y nunca por
  sus mediadores ni por las variables posteriores. Errores agrupados por el conglomerado único
  ``country_cluster`` (país_v001).

Decisiones (declaradas en los reportes B2 y B3):
- Controles base = efectos fijos de país, año de nacimiento del niño (categórico), edad de la madre,
  orden de nacimiento, sexo del niño y nacimiento múltiple.
- La región de residencia (v101) se mide en la entrevista, como la residencia urbana; entra
  como ``C(country_region)`` (que anida el país) solo donde la residencia urbana es un control
  legítimo (agua/inodoro y niveles posteriores). En educación y alfabetización, efecto fijo de país.
- La residencia en la infancia (v103) es previa a todo y se incluye en todas las intervenciones.
- Espaciamiento conserva ``previous_child_deaths`` (muertes de hermanos previas a la concepción) y la
  exclusión de primogénitos del WLS original.
- Agua e inodoro no se ajustan entre sí (mismo nivel de la jerarquía).
- Controlar por espaciamiento en toda la población se hace con ``optimal_birth_spacing`` +
  ``is_firstborn`` (los primogénitos tienen espaciamiento = 1 por construcción).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List

TRATAMIENTOS = [
    "optimal_birth_spacing", "toilet_flush", "delivery_skilled", "maternal_literacy",
    "tetanus_prenatal", "water_piped", "prenatal_skilled", "treatment_maternal_edu",
]
"""Mismo orden que el catálogo del cuaderno 05."""

ETIQUETAS = {
    "treatment_maternal_edu": "Educación materna secundaria o más",
    "maternal_literacy": "Alfabetización materna",
    "water_piped": "Agua por red",
    "toilet_flush": "Inodoro con descarga",
    "optimal_birth_spacing": "Espaciamiento ≥ 24 meses",
    "prenatal_skilled": "Control prenatal calificado",
    "tetanus_prenatal": "Vacuna antitetánica",
    "delivery_skilled": "Parto calificado",
}

PERINATALES = ["delivery_skilled", "prenatal_skilled", "tetanus_prenatal"]


@dataclass
class Especificacion:
    tratamiento: str
    controles: List[str]
    poblacion: str            # "todos" | "multiparas" | "clinica_5"
    cluster: str              # columna de agrupamiento de los errores
    ajuste: str
    desenlace: str = "infant_mortality"
    peso: str = "sample_weight"
    notas: List[str] = field(default_factory=list)

    def formula(self, desenlace: str | None = None) -> str:
        return f"{desenlace or self.desenlace} ~ {self.tratamiento} + " + " + ".join(self.controles)

    def columnas(self) -> List[str]:
        cols = [self.tratamiento, self.desenlace, self.peso, self.cluster, "country_code"]
        for term in self.controles:
            m = re.fullmatch(r"C\((\w+)\)", term)
            cols.append(m.group(1) if m else term)
        return list(dict.fromkeys(cols))


# ---------------------------------------------------------------------------------------------
# Especificación original (cuaderno 05, celda 5)
# ---------------------------------------------------------------------------------------------
_BASE_ORIGINAL = ["household_assets_score", "urban_residence", "mother_age",
                  "mother_birth_year", "child_female", "partner_agricultural"]


def _original(t: str) -> Especificacion:
    ctrl = list(_BASE_ORIGINAL)
    if t == "optimal_birth_spacing":
        ctrl += ["birth_order", "previous_child_deaths"]
    ctrl += ["C(childhood_residence)", "C(country_region)"]
    return Especificacion(t, ctrl, _poblacion(t), "cluster_id", "original")


# ---------------------------------------------------------------------------------------------
# Especificación jerárquica (Victora et al., 1997)
# ---------------------------------------------------------------------------------------------
BASE = ["C(child_birth_year)", "mother_age", "birth_order", "child_female", "is_twin"]
ORIGEN = ["C(childhood_residence)"]
# B20: educación de la pareja con el «no sabe» (v701 = 8) como faltante, más su indicador (datos.py)
SOCIOECONOMICO = ["urban_residence", "household_assets_score", "partner_agricultural",
                  "partner_edu_secondary_v2", "falta_partner_edu_secondary"]
EDUCACION = ["treatment_maternal_edu", "maternal_literacy"]

_VICTORA: Dict[str, List[str]] = {}
# Ajuste de B2 (revisión del usuario): el orden de nacimiento y la edad de la madre al parto son posteriores a la
# educación (mediadores vía fecundidad); el año de nacimiento del niño, junto con el de la madre, equivale a la edad
# al parto. El efecto total de la educación se ajusta por variables de la madre previas a su escolaridad.
PREVIOS_EDUCACION = ["C(country_code)", "mother_birth_year", "C(childhood_residence)", "child_female", "is_twin"]
_VICTORA["treatment_maternal_edu"] = list(PREVIOS_EDUCACION)
_VICTORA["maternal_literacy"] = PREVIOS_EDUCACION + ["treatment_maternal_edu"]
# Especificación del primer B2 (68ad0be), conservada para la sensibilidad
B2_PRIMERA = {"treatment_maternal_edu": ["C(country_code)"] + BASE + ORIGEN,
              "maternal_literacy": ["C(country_code)"] + BASE + ORIGEN + ["treatment_maternal_edu"]}
_HOGAR = ["C(country_region)"] + BASE + ORIGEN + EDUCACION + SOCIOECONOMICO
_VICTORA["water_piped"] = list(_HOGAR)
_VICTORA["toilet_flush"] = list(_HOGAR)
_VICTORA["optimal_birth_spacing"] = _HOGAR + ["water_piped", "toilet_flush", "previous_child_deaths"]
_VICTORA["prenatal_skilled"] = _HOGAR + ["water_piped", "toilet_flush", "previous_child_deaths",
                                         "optimal_birth_spacing", "is_firstborn"]
_VICTORA["tetanus_prenatal"] = _VICTORA["prenatal_skilled"] + ["prenatal_skilled"]
_VICTORA["delivery_skilled"] = _VICTORA["tetanus_prenatal"] + ["tetanus_prenatal"]


def _poblacion(t: str) -> str:
    if t == "optimal_birth_spacing":
        return "multiparas"
    if t in ("delivery_skilled", "prenatal_skilled"):
        return "clinica_5"
    return "todos"


def especificacion(t: str, ajuste: str = "victora", geografia: str | None = None) -> Especificacion:
    """Devuelve la especificación del WLS para la intervención ``t``.

    ``geografia`` permite sustituir el término geográfico (``"C(country_code)"`` o
    ``"C(country_region)"``) para los análisis de sensibilidad de B2.
    """
    if ajuste == "original":
        return _original(t)
    if ajuste != "victora":
        raise ValueError(f"Ajuste desconocido: {ajuste}")
    ctrl = list(_VICTORA[t])
    if geografia is not None:
        ctrl = [geografia if c in ("C(country_code)", "C(country_region)") else c for c in ctrl]
    pob = _poblacion(t)
    notas = []
    if t == "tetanus_prenatal":
        pob = "clinica_5"
        notas.append("Se ajusta por control prenatal, que Brasil no mide: la población pasa a 5 países.")
    return Especificacion(t, ctrl, pob, "country_cluster", "victora", notas=notas)


# ---------------------------------------------------------------------------------------------
# Tabla de controles por intervención (pasa a la tesis en el Bloque D)
# ---------------------------------------------------------------------------------------------
_CANDIDATAS = [
    ("C(country_code)", "Efectos fijos de país"),
    ("C(country_region)", "Efectos fijos de país-región (v101, entrevista)"),
    ("C(child_birth_year)", "Año de nacimiento del niño (b2)"),
    ("mother_birth_year", "Año de nacimiento de la madre (v010)"),
    ("mother_age", "Edad de la madre al parto"),
    ("birth_order", "Orden de nacimiento"),
    ("child_female", "Sexo del niño"),
    ("is_twin", "Nacimiento múltiple"),
    ("C(childhood_residence)", "Residencia en la infancia (v103)"),
    ("treatment_maternal_edu", "Educación materna"),
    ("maternal_literacy", "Alfabetización materna"),
    ("urban_residence", "Residencia urbana (entrevista)"),
    ("household_assets_score", "Índice de bienes (entrevista; sin agua ni inodoro)"),
    ("partner_agricultural", "Ocupación agrícola de la pareja"),
    ("partner_edu_secondary_v2", "Educación secundaria de la pareja (v701 ∈ {2, 3}; «no sabe» = faltante)"),
    ("falta_partner_edu_secondary", "Indicador de educación de la pareja faltante o «no sabe»"),
    ("water_piped", "Agua por red (entrevista)"),
    ("toilet_flush", "Inodoro con descarga (entrevista)"),
    ("previous_child_deaths", "Muertes de hermanos previas a la concepción"),
    ("optimal_birth_spacing", "Espaciamiento ≥ 24 meses"),
    ("prenatal_skilled", "Control prenatal calificado"),
    ("tetanus_prenatal", "Vacuna antitetánica"),
    ("delivery_skilled", "Parto calificado"),
]

_NIVEL = {  # posición en la jerarquía (menor = más distal)
    "C(country_code)": 0, "C(child_birth_year)": 0, "mother_birth_year": 0, "mother_age": 0, "birth_order": 0,
    "child_female": 0, "is_twin": 0, "C(childhood_residence)": 0,
    "treatment_maternal_edu": 1, "maternal_literacy": 1.5,
    "C(country_region)": 2, "urban_residence": 2, "household_assets_score": 2,
    "partner_agricultural": 2, "partner_edu_secondary_v2": 2, "falta_partner_edu_secondary": 2,
    "water_piped": 3, "toilet_flush": 3, "previous_child_deaths": 3.5,
    "optimal_birth_spacing": 4, "prenatal_skilled": 5, "tetanus_prenatal": 6, "delivery_skilled": 7,
}
_NIVEL_T = {"treatment_maternal_edu": 1, "maternal_literacy": 1.5, "water_piped": 3, "toilet_flush": 3,
            "optimal_birth_spacing": 4, "prenatal_skilled": 5, "tetanus_prenatal": 6, "delivery_skilled": 7}


def tabla_controles() -> "pd.DataFrame":
    import pandas as pd
    filas = []
    for t in ["treatment_maternal_edu", "maternal_literacy", "water_piped", "toilet_flush",
              "optimal_birth_spacing", "prenatal_skilled", "tetanus_prenatal", "delivery_skilled"]:
        esp = especificacion(t, "victora")
        for var, desc in _CANDIDATAS:
            if var == t:
                continue
            if var == "mother_birth_year" and t not in ("treatment_maternal_edu", "maternal_literacy"):
                continue  # en las intervenciones próximas la cohorte queda cubierta por el año del niño y la edad
            incluida = var in esp.controles
            nt, nv = _NIVEL_T[t], _NIVEL[var]
            if incluida:
                rol = "confusor previo"
                if var == "mother_birth_year":
                    just = "Cohorte de nacimiento de la madre: anterior a su escolaridad."
                elif nv == 0:
                    just = "Demográfica u origen, determinada antes del nacimiento y de la intervención."
                elif var == "C(country_region)":
                    just = "Geografía de la entrevista; legítima desde el nivel del hogar (como urbano)."
                elif var == "is_firstborn":
                    just = "Separa a los primogénitos, cuyo espaciamiento es 1 por construcción."
                else:
                    just = "Nivel anterior de la jerarquía: puede causar la intervención y la mortalidad."
            elif t in ("treatment_maternal_edu", "maternal_literacy") and var in ("mother_age", "birth_order", "C(child_birth_year)"):
                rol = "mediador excluido"
                just = ("Posterior a la educación de la madre: la escolaridad cambia el calendario y el número de "
                        "hijos." if var != "C(child_birth_year)" else
                        "Con el año de nacimiento de la madre equivale a ajustar por la edad al parto (mediador).")
            elif var == "C(country_code)" and "C(country_region)" in esp.controles:
                rol, just = "confusor previo", "Anidado en C(country_region), que ya contiene el efecto de país."
            elif nv == nt or (t in ("water_piped", "toilet_flush") and var in ("water_piped", "toilet_flush")):
                rol, just = "mediador excluido", "Mismo nivel de la jerarquía; no se ajustan entre sí."
            elif t in ("treatment_maternal_edu", "maternal_literacy") and var == "C(country_region)":
                rol, just = "mediador excluido", "Región en la entrevista: puede ser consecuencia de la educación (migración)."
            elif nv > nt and t in ("treatment_maternal_edu", "maternal_literacy"):
                rol, just = "mediador excluido", "Posible consecuencia de la educación que lleva a la mortalidad."
            elif t in ("water_piped", "toilet_flush") and var == "previous_child_deaths":
                rol, just = "mediador excluido", ("Las muertes previas de hermanos pueden deberse a las mismas condiciones "
                                                  "del hogar; están en la vía del agua y el inodoro hacia la mortalidad.")
            elif t == "optimal_birth_spacing" and var in ("prenatal_skilled", "tetanus_prenatal", "delivery_skilled"):
                rol, just = "posterior excluido", "Atención del hijo índice: ocurre después de la concepción."
            elif nv > nt:
                rol, just = ("mediador excluido" if var != "delivery_skilled" or t != "tetanus_prenatal"
                             else "posterior excluido"), "Ocurre después de la intervención; está en su camino causal."
            else:
                rol, just = "no aplica", "Variable no usada en esta especificación."
            filas.append({"intervencion": t, "variable": var, "descripcion": desc, "rol": rol,
                          "justificacion": just})
        if t == "prenatal_skilled" or t == "tetanus_prenatal" or t == "delivery_skilled":
            filas.append({"intervencion": t, "variable": "is_firstborn",
                          "descripcion": "Indicador de primogénito", "rol": "confusor previo",
                          "justificacion": "Acompaña al espaciamiento: los primogénitos tienen espaciamiento = 1 por construcción."})
    return pd.DataFrame(filas)
