"""
proyecto_final.src.data.multicausal
===================================
Módulo de extracción y armonización multivariable en alta dimensión
bajo el marco conceptual de determinantes de salud infantil de Mosley & Chen (1984).
"""

from pathlib import Path
import json
from typing import Optional, Tuple
import pandas as pd
import numpy as np

from ..config import PROCESSED_DIR


MOSLEY_CHEN_CATEGORIES = {
    "maternal_biological": "Factores Maternos y Biológicos (Proximate Biological)",
    "environmental_wash": "Medio Ambiente, Infraestructura y WASH (Environmental Contamination)",
    "clinical_health_care": "Atención Médica y Cuidados Clínicos (Health Care / Control)",
    "socioeconomic": "Factores Socioeconómicos del Hogar y Contexto (Socioeconomic Determinants)",
    "origin_confounders": "Confusores Estructurales de Origen Pre-Tratamiento (Baseline Origin Confounders)",
    "outcomes": "Variables de Resultado / Mortalidad (Health Outcomes)",
    "outcomes_censored_residual": "Desenlaces con Censura Residual por la Derecha (Residual Censored Outcomes)",
    "survey_design": "Diseño de Muestreo y Ponderadores (Complex Survey Design)"
}


def build_multicausal_cohort(
    df_raw: pd.DataFrame,
    labels_meta: Optional[dict] = None,
    country_code: Optional[str] = "BO"
) -> Tuple[pd.DataFrame, dict]:
    """
    Construye la cohorte armonizada multivariable en alta dimensión a partir del archivo
    Births Recode (BR) del DHS Program, estructurando más de 40 variables según el
    marco analítico de Mosley & Chen (1984).

    Parameters
    ----------
    df_raw : pd.DataFrame
        Microdato original en formato DataFrame (por ejemplo, BOBR01).
    labels_meta : dict, optional
        Metadatos de etiquetas de variables y valores del DHS.

    Returns
    -------
    Tuple[pd.DataFrame, dict]
        DataFrame limpio y armonizado, y diccionario con el catálogo de variables multicausales.
    """
    # 1. Filtro metodológico y de exposición completa (12 a 59 meses):
    #    Mitiga el sesgo de recuerdo (recall bias, < 60 meses) y elimina por completo
    #    la censura por la derecha (right-censoring) para el desenlace de mortalidad infantil (>= 12 meses)
    #    (ver correcciones.md, punto 1.1).
    age_months_sample = df_raw["v008"] - df_raw["b3"]
    mask_exposure = (age_months_sample >= 12) & (age_months_sample < 60)
    df = df_raw.loc[mask_exposure].copy()

    cohort = pd.DataFrame(index=df.index)

    # -------------------------------------------------------------------------
    # A. IDENTIFICADORES Y DISEÑO MUESTRAL COMPLEJO
    # -------------------------------------------------------------------------
    cohort["cluster_id"] = df["v001"].astype(int)
    # Normalización DHS estándar: v005 / 1,000,000
    cohort["sample_weight"] = df["v005"].astype(float) / 1_000_000.0

    # -------------------------------------------------------------------------
    # B. OUTCOMES DE MORTALIDAD (Y)
    # -------------------------------------------------------------------------
    # b5: 1 = vivo, 0 = muerto. b7: edad al morir en meses completados
    is_dead = (df["b5"] == 0)
    cohort["infant_mortality"] = (is_dead & (df["b7"] < 12)).astype(int)
    cohort["neonatal_mortality"] = (is_dead & (df["b7"] == 0)).astype(int)
    # Advertencia metodológica: en la ventana de cohorte retrospectiva de 12 a 59 meses,
    # under5_mortality presenta censura residual por la derecha (ningún niño vivo completó 60m
    # y el 51.2% tiene < 36m de edad a la entrevista). No debe usarse como desenlace causal primario
    # sin un modelo formal de análisis de supervivencia.
    cohort["under5_mortality"] = (is_dead & (df["b7"] < 60)).astype(int)

    # -------------------------------------------------------------------------
    # C. FACTORES MATERNOS Y BIOLÓGICOS (Mosley-Chen: Proximate Biological)
    # -------------------------------------------------------------------------
    # Edad de la madre al momento del parto (sincronizada con cohorte armonizada)
    cohort["mother_age"] = ((df["b3"] - df["v011"]) // 12).astype(int)
    cohort["mother_birth_year"] = df["v010"].astype(int)
    cohort["mother_teen_pregnancy"] = (cohort["mother_age"] < 20).astype(int)
    # Imputación de edad al primer parto: si no se reporta, no puede exceder la edad al parto actual
    cohort["mother_age_first_birth"] = df["v212"].fillna(cohort["mother_age"]).astype(int)
    
    cohort["child_female"] = (df["b4"] == 2).astype(int)
    cohort["is_twin"] = (df["b0"] > 0).astype(int)
    cohort["birth_order"] = df["bord"].astype(int)
    cohort["is_firstborn"] = (df["bord"] == 1).astype(int)
    
    # Intervalo intergenésico precedente (b11 en meses).
    # Para primogénitos no existe intervalo previo: se imputa con la mediana de multíparas y se acompaña con is_firstborn
    median_interval = df["b11"].dropna().median()
    cohort["birth_interval_months"] = df["b11"].fillna(median_interval).astype(float)
    cohort["short_birth_interval"] = ((df["b11"] < 24) & (df["bord"] > 1)).astype(int)
    
    cohort["total_children_born"] = df["v201"].astype(int)
    
    # Muertes previas de hermanos ocurridas estrictamente antes del nacimiento del niño índice:
    # Para evitar cualquier fuga mecánica de información o confusión post-tratamiento
    # (ver auditoría v4 observación 1.25 y 4.2), se exige que el hermano haya nacido antes (bord_sib < bord)
    # y que su defunción haya ocurrido antes del nacimiento del niño índice (b3_sib + b7_sib < b3).
    if "caseid" in df_raw.columns and "bord" in df_raw.columns and "b7" in df_raw.columns:
        sibs = df_raw[["caseid", "bord", "b3", "b5", "b7"]].copy()
        sibs_dead = sibs[sibs["b5"] == 0].copy()
        sibs_dead["death_cmc"] = sibs_dead["b3"] + sibs_dead["b7"].fillna(0)
        
        merged_sibs = df[["caseid", "bord", "b3"]].reset_index().merge(
            sibs_dead[["caseid", "bord", "death_cmc"]],
            on="caseid",
            suffixes=("", "_sib"),
            how="left"
        )
        valid_prev = merged_sibs[
            (merged_sibs["bord_sib"] < merged_sibs["bord"]) &
            (merged_sibs["death_cmc"] < merged_sibs["b3"])
        ]
        counts = valid_prev.groupby("index").size()
        cohort["previous_child_deaths"] = pd.Series(
            df.index.map(counts).fillna(0).values,
            index=df.index,
            dtype=int
        )
    else:
        # Fallback si no está caseid: excluir la propia muerte del niño si falleció
        other_deaths = (df["v206"].fillna(0) + df["v207"].fillna(0)) - (df["b5"] == 0).astype(int)
        cohort["previous_child_deaths"] = other_deaths.clip(lower=0).astype(int)

    # -------------------------------------------------------------------------
    # D. MEDIO AMBIENTE, INFRAESTRUCTURA Y WASH (Mosley-Chen: Environmental Contamination)
    # -------------------------------------------------------------------------
    # v113: fuente de agua para beber. 1 = red pública/acueducto
    cohort["water_piped"] = (df["v113"] == 1).astype(int)
    # Agua no segura: río, acequia, pozo no protegido o camión (5, 6, 7)
    cohort["water_unimproved"] = df["v113"].isin([5, 6, 7, 9]).astype(int)
    
    # v116: tipo de inodoro / letrina. 1 = alcantarillado, 2 = pozo séptico
    cohort["toilet_flush"] = df["v116"].isin([1, 2]).astype(int)
    cohort["toilet_unimproved"] = df["v116"].isin([4]).astype(int) # sin baño / otro
    
    # Activos del hogar y nivel socioeconómico de infraestructura
    cohort["has_bicycle"] = (df["v123"] == 1).astype(int)
    cohort["has_motorcycle"] = (df["v124"] == 1).astype(int)
    cohort["has_car"] = (df["v125"] == 1).astype(int)
    cohort["has_tractor"] = (df["v126"] == 1).astype(int)
    cohort["watches_tv_weekly"] = (df["v110"] == 1).astype(int)
    cohort["listens_radio_daily"] = (df["v111"] == 1).astype(int)
    
    # Índice de activos materiales del hogar
    cohort["household_assets_score"] = (
        cohort["has_bicycle"] +
        cohort["has_motorcycle"] * 2 +
        cohort["has_car"] * 3 +
        cohort["has_tractor"] * 3 +
        cohort["watches_tv_weekly"] +
        cohort["listens_radio_daily"]
    ).astype(float)
    
    # Nota metodológica (auditoría v4 observación 1.25): Se excluye household_members (v136)
    # debido a que su recuento en la entrevista incluye al niño índice si está vivo y lo excluye
    # si falleció, compartiendo el mismo mecanismo espurio de fuga condicionado a supervivencia.

    # -------------------------------------------------------------------------
    # E. ATENCIÓN MÉDICA Y CUIDADOS CLÍNICOS (Mosley-Chen: Health Care Control)
    # -------------------------------------------------------------------------
    # m1: vacuna antitetánica previa al parto (1 = sí).
    # Se preservan valores NaN originales para evitar sesgo espurio por clasificación forzada a 0 (1.25).
    cohort["tetanus_prenatal"] = np.where(df["m1"].isna(), np.nan, (df["m1"] == 1).astype(float))
    
    # m2: atención prenatal. 1 = médico, 2 = enfermera calificada, 3 = partera calificada, 0 = nadie
    cohort["prenatal_skilled"] = np.where(df["m2"].isna(), np.nan, df["m2"].isin([1, 2, 3]).astype(float))
    cohort["prenatal_none"] = np.where(df["m2"].isna(), np.nan, (df["m2"] == 0).astype(float))
    
    # m3: asistencia al parto. 1 = médico, 2 = enfermera calificada, 3 = partera calificada
    cohort["delivery_skilled"] = np.where(df["m3"].isna(), np.nan, df["m3"].isin([1, 2, 3]).astype(float))
    cohort["delivery_home_unskilled"] = np.where(df["m3"].isna(), np.nan, df["m3"].isin([4, 5, 0]).astype(float))
    
    # Nota metodológica (auditoría v3 observación 4.2): Se excluyen las variables post-natales
    # como carné de salud (h1) e inmunizaciones infantiles (h2, h4, h9), dado que solo se recolectan
    # para niños vivos a la entrevista (100% missing en fallecidos), lo que inducía una severa
    # fuga del desenlace y causalidad inversa mecánica en los análisis multicausales.

    # -------------------------------------------------------------------------
    # F. FACTORES SOCIOECONÓMICOS Y GEOGRÁFICOS (Mosley-Chen: Socioeconomic Determinants)
    # -------------------------------------------------------------------------
    cohort["treatment_maternal_edu"] = (df["v106"] >= 2).astype(int)
    cohort["maternal_edu_years"] = df["v133"].fillna(df["v133"].median()).astype(float)
    # v108: 1 = reads easily, 2 = reads with difficulty, 3 = cannot read.
    # Codificación binaria estricta: 1 únicamente para lectura fluida (v108 == 1); {2, 3} -> 0.
    cohort["maternal_literacy"] = (df["v108"] == 1).astype(int)
    
    # Pareja / Esposo
    cohort["partner_edu_secondary"] = (df["v701"] >= 2).astype(int)
    cohort["partner_agricultural"] = (df["v705"].isin([4, 5])).astype(int)
    
    # Trabajo de la madre
    cohort["mother_currently_working"] = (df["v714"] == 1).astype(int)
    
    # Geografía y urbanismo
    cohort["urban_residence"] = (df["v102"] == 1).astype(int)
    # Residencia de origen en la infancia (confusores pre-tratamiento basales de origen):
    # Se preservan las categorías originales (1=ciudad, 2=pueblo, 3=campo) manteniendo NaNs explícitos
    cohort["childhood_residence"] = df["v103"]
    cohort["region"] = df["v101"]  # Código de región nacional original
    
    # Regionalización ecológica específica de Bolivia (Altiplano, Valle, Llanos).
    # Para países distintos a Bolivia se codifica 0 para evitar atribuir regiones bolivianas a otros países (1.25)
    is_bolivia = (country_code == "BO") if country_code is not None else True
    if is_bolivia:
        cohort["region_altiplano"] = (df["v101"] == 1).astype(int)
        cohort["region_valle"] = (df["v101"] == 2).astype(int)
        cohort["region_llanos"] = (df["v101"] == 3).astype(int)
    else:
        cohort["region_altiplano"] = 0
        cohort["region_valle"] = 0
        cohort["region_llanos"] = 0

    # Catálogo estructurado de variables con su rol en la tesis
    var_catalog = {
        col: {
            "category": _infer_category(col),
            "dtype": str(cohort[col].dtype),
            "missing_count": int(cohort[col].isna().sum()),
            "unique_values": int(cohort[col].nunique()),
            "censoring_warning": (
                "Censura residual por la derecha en ventana retrospectiva 12-59 meses: ningún infante "
                "vivo ha completado 60 meses de exposición al riesgo al momento de la entrevista. "
                "No debe usarse como desenlace causal primario sin modelación formal de análisis de supervivencia."
                if col == "under5_mortality" else None
            )
        }
        for col in cohort.columns
    }

    return cohort, var_catalog


def _infer_category(col_name: str) -> str:
    """Clasifica cada columna en una categoría del marco Mosley-Chen."""
    if col_name in ["infant_mortality", "neonatal_mortality"]:
        return "outcomes"
    if col_name == "under5_mortality":
        return "outcomes_censored_residual"
    if col_name in ["cluster_id", "sample_weight", "country_code", "country_region"]:
        return "survey_design"
    if col_name in [
        "mother_age", "mother_birth_year", "mother_teen_pregnancy",
        "mother_age_first_birth", "child_female", "is_twin", "birth_order",
        "is_firstborn", "birth_interval_months", "short_birth_interval",
        "total_children_born", "previous_child_deaths"
    ]:
        return "maternal_biological"
    if col_name in [
        "water_piped", "water_unimproved", "toilet_flush", "toilet_unimproved",
        "has_bicycle", "has_motorcycle", "has_car", "has_tractor",
        "watches_tv_weekly", "listens_radio_daily", "household_assets_score"
    ]:
        return "environmental_wash"
    if col_name in [
        "tetanus_prenatal", "prenatal_skilled", "prenatal_none",
        "delivery_skilled", "delivery_home_unskilled"
    ]:
        return "clinical_health_care"
    if col_name in ["childhood_residence", "region", "region_altiplano", "region_valle", "region_llanos"]:
        return "origin_confounders"
    return "socioeconomic"


def generate_and_save_multicausal_dataset(
    country: str = "BO",
    save_parquet: bool = True
) -> pd.DataFrame:
    """
    Carga el archivo raw de nacimientos, procesa el espacio multivariable completo
    y guarda el resultado en el directorio oficial datasets/processed/{country}/.
    """
    country_dir = PROCESSED_DIR / country
    raw_path = country_dir / f"{country}BR01.parquet"
    labels_path = country_dir / f"{country}BR01_labels.json"

    if not raw_path.exists():
        raise FileNotFoundError(f"No se encontró el archivo base en {raw_path}")

    df_raw = pd.read_parquet(raw_path)
    labels = None
    if labels_path.exists():
        with open(labels_path, "r", encoding="utf-8") as f:
            labels = json.load(f)

    cohort, catalog = build_multicausal_cohort(df_raw, labels, country_code=country)

    if save_parquet:
        out_parquet = country_dir / f"{country}BR01_multicausal_highdim.parquet"
        out_meta = country_dir / f"{country}BR01_multicausal_metadata.json"

        cohort.to_parquet(out_parquet, index=False)
        with open(out_meta, "w", encoding="utf-8") as f:
            json.dump(catalog, f, indent=2, ensure_ascii=False)

        print(f"Dataset multicausal persistido exitosamente en: {out_parquet}")
        print(f"Metadatos guardados en: {out_meta}")
        print(f"Dimensiones finales: {cohort.shape} ({cohort.shape[1]} variables en matriz analítica)")

    return cohort


def generate_and_save_regional_multicausal_dataset(
    countries: list = None,
    save_parquet: bool = True
) -> pd.DataFrame:
    """
    Genera la megacohorte regional multicausal unificada para América Latina y el Caribe,
    integrando las encuestas armonizadas de los países disponibles.
    """
    if countries is None:
        countries = ["BO", "CO", "PE", "BR", "DR", "GU"]

    cohorts = []
    global_meta = {}

    for ctry in countries:
        try:
            cohort = generate_and_save_multicausal_dataset(ctry, save_parquet=True)
            cohort["country_code"] = ctry
            cohort["country_region"] = ctry + "_" + cohort["region"].astype(str)
            cohorts.append(cohort)
            print(f"  [OK] Cohorte {ctry} procesada: {len(cohort):,} nacimientos.")
        except Exception as e:
            print(f"  [ALERTA] No se pudo procesar país {ctry}: {e}")

    if not cohorts:
        raise ValueError("No se pudo procesar ninguna cohorte nacional.")

    unified_df = pd.concat(cohorts, ignore_index=True)

    if save_parquet:
        regional_path = PROCESSED_DIR / "multicausal_latin_america_highdim.parquet"
        regional_meta_path = PROCESSED_DIR / "multicausal_latin_america_metadata.json"

        unified_df.to_parquet(regional_path, index=False)
        
        # Guardar catálogo consolidado
        catalog = {
            col: {
                "category": _infer_category(col),
                "dtype": str(unified_df[col].dtype),
                "missing_count": int(unified_df[col].isna().sum()),
                "unique_values": int(unified_df[col].nunique()),
                "censoring_warning": (
                    "Censura residual por la derecha en ventana retrospectiva 12-59 meses: ningún infante "
                    "vivo ha completado 60 meses de exposición al riesgo al momento de la entrevista. "
                    "No debe usarse como desenlace causal primario sin modelación formal de análisis de supervivencia."
                    if col == "under5_mortality" else None
                )
            }
            for col in unified_df.columns
        }
        with open(regional_meta_path, "w", encoding="utf-8") as f:
            json.dump(catalog, f, indent=2, ensure_ascii=False)

        print(f"\nMEGACOHORTE REGIONAL GENERADA:")
        print(f"- Ruta Parquet: {regional_path}")
        print(f"- Dimensiones: {unified_df.shape[0]:,} filas x {unified_df.shape[1]} columnas")
        print(f"- Países incluidos: {countries}")
        print(f"- Total valores nulos: {unified_df.isna().sum().sum()}")

    return unified_df


if __name__ == "__main__":
    generate_and_save_regional_multicausal_dataset()

