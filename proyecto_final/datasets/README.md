# Datasets del DHS Program (Demographic and Health Surveys)

Esta carpeta contiene la infraestructura de datos para el proyecto de grado en **Causal Deep Learning**, centralizando 107 encuestas demográficas y de salud de 15 países de América Latina y el Caribe (lista oficial DHS).

---

## 1. Estructura Limpia del Proyecto

El código fuente se encuentra separado en [`proyecto_final/src/`](../src/), mientras que esta carpeta `proyecto_final/datasets/` contiene exclusivamente datos y metadatos:

```
proyecto_final/
├── datasets/                      <-- EXCLUSIVO PARA DATOS Y METADATOS
│   ├── raw/                       # Archivos ZIP originales organizados por código de país (BO, CO, PE, ...)
│   ├── processed/                 # Archivos Parquet de alto rendimiento (.parquet), Stata (.dta) y etiquetas
│   │   └── BO/                    # Ej: BOBR01.parquet, BOBR01_labels.json, BOBR01FL.dta
│   ├── metadata/                  # Catálogos y metadatos oficiales del DHS
│   │   ├── datasets_catalog.csv   # Catálogo consolidado de los 107 datasets (años, muestras, fases, URLs)
│   │   ├── surveys_metadata.json  # Metadatos de encuestas desde el API del DHS
│   │   └── urlslist_239923.txt    # Copia local íntegra de la lista de URLs
│   └── README.md                  # Esta documentación de datos
├── src/                           <-- CÓDIGO FUENTE
│   ├── __init__.py                # Exportaciones directas del paquete
│   ├── config.py                  # Rutas centralizadas y configuración global
│   ├── data/                      # Módulos de datos (descarga, procesamiento y carga)
│   │   ├── __init__.py
│   │   ├── loader.py              # Funciones load_dataset, get_catalog, search_variables
│   │   ├── downloader.py          # Script CLI de descarga con sesión/cookies DHS
│   │   └── organizer.py           # Pipeline de extracción y conversión a Parquet
│   ├── models/                    # Modelos de Causal Deep Learning (TARNet, Dragonnet, etc.)
│   └── utils/                     # Utilidades generales (DAGs, métricas causales)
└── notebooks/                     # Jupyter Notebooks de análisis y experimentación
```

---

## 2. Los 15 Países y Tipos de Recodificación

Los 107 datasets corresponden a dos recodificaciones estandarizadas del DHS:
- **BR (Births Recode):** 54 datasets. Registro de nacimientos de las mujeres entrevistadas, historial obstétrico, controles prenatales, atención del parto, vacunas y mortalidad infantil.
- **KR (Children's Recode):** 53 datasets. Registro de niños de 0 a 5 años (peso, talla, nutrición, lactancia, vacunas y episodios recientes de diarrea/fiebre).

| Código | País | Total Encuestas | Años Disponibles |
| :---: | :--- | :---: | :--- |
| `BO` | Bolivia | 10 | 1989, 1994, 1998, 2003, 2008 |
| `BR` | Brasil | 6 | 1986, 1991, 1996 |
| `CO` | Colombia | 14 | 1986, 1990, 1995, 2000, 2005, 2010, 2015 |
| `DR` | República Dominicana | 18 | 1986, 1991, 1996, 1999, 2002, 2007, 2013 |
| `EC` | Ecuador | 2 | 1987 |
| `ES` | El Salvador | 1 | 1985 |
| `GU` | Guatemala | 8 | 1987, 1995, 1998-1999, 2014-2015 |
| `GY` | Guyana | 4 | 2005, 2009 |
| `HN` | Honduras | 4 | 2005-2006, 2011-2012 |
| `HT` | Haití | 10 | 1994-1995, 2000, 2005-2006, 2012, 2016-2017 |
| `MX` | México | 2 | 1987 |
| `NC` | Nicaragua | 4 | 1998, 2001 |
| `PE` | Perú | 20 | 1986, 1991-1992, 1996, 2000, 2004-2008, 2009, 2010, 2011, 2012 |
| `PY` | Paraguay | 2 | 1990 |
| `TT` | Trinidad y Tobago | 2 | 1987 |

---

## 3. Cómo Descargar los Datasets

Debido a que el DHS Program restringe el acceso a microdatos a usuarios registrados:

### Método A: Descarga en el navegador con Gestor de Descargas (Recomendado)
1. Inicia sesión en [https://dhsprogram.com](https://dhsprogram.com) en tu navegador.
2. Instala una extensión como **Chrono Download Manager** (Chrome/Edge) o **DownThemAll!** (Firefox/Chrome).
3. Importa o pega las URLs oficiales descargadas desde tu cuenta DHS en la extensión.
4. Una vez descargados los archivos `.zip` en tu carpeta de descargas, ejecuta:
   ```bash
   python -m proyecto_final.src.data.organizer --source <RUTA_DESCARGAS>
   ```
   El script moverá los `.zip` a `datasets/raw/<País>/`, los descomprimirá en `datasets/processed/<País>/` y generará los archivos `.parquet` y sus diccionarios de variables.

### Método B: Descarga automática con Cookie de Sesión
1. Inicia sesión en [https://dhsprogram.com](https://dhsprogram.com).
2. Abre la consola de desarrollador (**F12**) -> pestaña **Network (Red)**.
3. Copia el valor del encabezado `Cookie`.
4. Ejecuta:
   ```bash
   # Descargar todos los datasets:
   python -m proyecto_final.src.data.downloader --cookie "<TU_COOKIE_DHS>"

   # O descargar países específicos:
   python -m proyecto_final.src.data.downloader --country CO,PE,BO --cookie "<TU_COOKIE_DHS>"
   ```
5. Luego procesa y optimiza para Pandas:
   ```bash
   python -m proyecto_final.src.data.organizer
   ```

---

## 4. Uso Directo en Pandas

Desde cualquier script o Jupyter Notebook (en la raíz o en `proyecto_final/notebooks/`), puedes importar las funciones directamente:

```python
import sys
# Asegurar la ruta al proyecto si es necesario
sys.path.insert(0, ".")

from proyecto_final.src import (
    get_catalog,
    list_available_datasets,
    load_dataset,
    get_labels,
    search_variables,
    load_country
)

# 1. Explorar el catálogo oficial de encuestas
catalog = get_catalog(country="CO", recode="BR")
print(catalog[["survey_year", "filename_stata", "status", "women_interviewed"]])

# 2. Cargar un dataset en Pandas en milisegundos
# Carga Bolivia 1989 Births Recode (22,338 filas x 517 columnas)
df = load_dataset(country="BO", year=1989, recode="BR")
print(f"Dimensiones del DataFrame: {df.shape}")
print(df.head())

# 3. Consultar diccionarios de variables y etiquetas
labels = get_labels(country="BO", name="BOBR01")
print("Descripción de b4:", labels["variable_labels"].get("b4"))      # 'sex of child'
print("Valores de b4:", labels["value_labels"].get("b4"))             # {'1': 'male', '2': 'female'}

# 4. Buscar variables por palabra clave
peso_vars = search_variables("weight", country="BO", name="BOBR01")
for var_name, var_desc in peso_vars.items():
    print(f"  {var_name}: {var_desc}")

# 5. Cargar con etiquetas descriptivas automáticas
# Si deseas que las categorías numéricas se conviertan automáticamente a texto ('male', 'female'):
df_labeled = load_dataset(country="BO", year=1989, recode="BR", apply_labels=True)
print(df_labeled["b4"].value_counts())
```

---

## 5. Variables Clave del DHS para Inferencia Causal

| Concepto Causal | Variables Típicas DHS | Descripción |
| :--- | :--- | :--- |
| **Tratamiento ($T$)** | `v106`, `v133` | Nivel educativo de la madre (años de escolaridad) |
| | `m14` | Número de visitas de atención prenatal |
| | `v113`, `v116` | Acceso a agua potable y saneamiento básico |
| | `v445` | Estado nutricional / Índice de masa corporal materno |
| **Resultado ($Y$)** | `b5` | Supervivencia infantil (niño vivo = 1, fallecido = 0) |
| | `b7` | Edad al morir en meses (mortalidad infantil) |
| | `m19`, `hw2` | Peso al nacer / Peso actual del menor |
| | `hw70`, `hw71`, `hw72` | Puntuaciones Z de desnutrición crónica (stunting, wasting) |
| **Confusores ($X$)** | `v012` | Edad actual de la madre |
| | `v190` | Índice de riqueza socioeconómica (quintil de riqueza) |
| | `v025` | Tipo de residencia (1 = Urbano, 2 = Rural) |
| | `b4` | Sexo del niño |
| | `bord` | Orden de nacimiento del hijo |
| | `v136` | Número de miembros en el hogar |
| | `v005` | Ponderador muestral de la encuesta (Sample Weight, normalizado dividiendo por 1,000,000) |
