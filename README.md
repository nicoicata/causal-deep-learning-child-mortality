# Comparación y Validación de Estimadores Causales en Mortalidad Infantil (DHS, América Latina)

> **Trabajo de grado — Pregrado en Ciencia de Datos, Universidad Externado de Colombia (2026)**  
> **Autores:** Nicolás Oicata Corredor & Sergio Prieto  
> **Repositorio público reproducible** (sin microdatos DHS con licencia restringida; incluye generador oficial de **datos sintéticos**).

---

## 📌 Descripción del Proyecto

Esta investigación evalúa y compara de manera rigurosa tres familias de estimadores causales sobre el impacto de **8 intervenciones de salud pública** en la mortalidad infantil en una cohorte regional armonizada de **19.741 nacimientos** en seis países de América Latina (**Bolivia, Brasil, Colombia, República Dominicana, Guatemala y Perú**, encuestas DHS 1986–1989):

1. **Econometría Causal Clásica:** WLS con errores agrupados por conglomerado (`país_v001`) bajo la jerarquía de confusores de Victora et al. (1997), IPW (Horvitz-Thompson y Hájek) y Propensity Score Matching (PSM).
2. **Descubrimiento Causal y Redes Neuronales:** NOTEARS para grafos acíclicos dirigidos (DAGs) y arquitecturas de *Causal Deep Learning* en PyTorch (**TARNet**, **Dragonnet** y **Multi-Head TARNet** con 10 semillas y partición agrupada por conglomerado).
3. **Modelos Generativos Latentes:** **CEVAE** (`pyro.contrib.cevae`, Pyro 1.9.2) evaluado por intervención para explorar sensibilidad frente a confusión no observada.

Además, el estudio implementa una batería completa de **refutación y validación empírica**: pruebas de placebo, controles negativos, confusores aleatorios, sensibilidad formal (*E-values* de VanderWeele & Ding y *Robustness Value* de Cinelli & Hazlett), análisis con un hijo por madre (SUTVA), armonización de agua e inodoro país por país y un **banco semisintético con efecto causal conocido**.

---

## 🔒 Aviso de Licencia y Datos DHS

Por términos de licencia del **DHS Program**, este repositorio **NO incluye**:
- Microdatos individuales (`datasets/raw/`, `*.dta`, `*.parquet`, `*.zip`).
- Diccionarios ni tablas de frecuencias CSPro propietarios (`*.MAP`, `*.FRQ`, `*.FRW`, `*_labels.json`).
- Pesos binarios de redes neuronales entrenadas sobre los microdatos (`*.pt`, `*.pth`, `*.ckpt`).

Solo se incluyen **tablas agregadas de resultados** (efectos e intervalos de confianza), el DAG regional (`.graphml`), el código fuente completo, los cuadernos sin salidas de registros individuales y un **generador de datos sintéticos** (`proyecto_final/src/bloque_b/sinteticos.py`) para ejecutar el pipeline de punta a punta sin microdatos.

Para solicitar acceso oficial a los microdatos DHS: <https://dhsprogram.com/data/new-user-registration.cfm>

---

## 🏗️ Estructura del Repositorio

```text
├── proyecto_final/
│   ├── src/
│   │   ├── data/            # Descarga, organización e integración de cohortes
│   │   ├── models/          # Utilidades de modelos causales
│   │   └── bloque_b/        # WLS, TARNet, CEVAE (Pyro), refutación, banco semisintético y sinteticos.py
│   ├── scripts/
│   │   ├── bloque_b/        # Scripts de estimación y validación (B1–B21)
│   │   └── tablas/          # Scripts reproducibles por tabla y figura de la tesis
│   ├── notebooks/           # Cuadernos 01–07 (salidas limpiadas para publicación)
│   ├── datasets/
│   │   ├── processed/       # Solo CSVs agregados y DAG regional (.graphml)
│   │   └── README.md        # Diccionario y guía de variables DHS
│   └── requirements.txt
├── REPRODUCIBILIDAD.md      # Guía paso a paso, tiempos y mapeo tabla → script
├── SEMILLAS.md              # Semillas aleatorias documentadas por etapa
├── requirements.txt
└── requirements-lock.txt    # Entorno exacto congelado (Python 3.14)
```

---

## ⚡ Inicio Rápido con Datos Sintéticos (sin licencia)

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux/macOS:
# source .venv/bin/activate

pip install -r requirements-lock.txt
cd proyecto_final

# 1. Generar archivos sintéticos puramente aleatorios con el esquema DHS
python -m src.bloque_b.sinteticos --destino ../datos_sinteticos --n-madres 800

# 2. Ejecutar estimación y refutación sobre datos sintéticos
# PowerShell:
$env:CDL_DATOS_DIR = "..\datos_sinteticos"
# Linux/macOS: export CDL_DATOS_DIR=../datos_sinteticos

python scripts/bloque_b/b3_victora.py
```

Consulta [REPRODUCIBILIDAD.md](REPRODUCIBILIDAD.md) para el orden completo de ejecución y [SEMILLAS.md](SEMILLAS.md) para las semillas utilizadas.

---

## 🛠️ Stack Tecnológico

`Python` · `PyTorch` · `Pyro` · `Pandas` · `NumPy` · `SciPy` · `Statsmodels` · `Scikit-Learn` · `NetworkX` · `Parquet` · `Jupyter`

---

## 📄 Licencia

Distribuido bajo licencia **MIT** (ver [LICENSE](LICENSE)) para el código original de los autores. Los datos del DHS Program están sujetos exclusivamente a la licencia de <https://dhsprogram.com>.
