# Reproducibilidad del análisis

Guía para volver a obtener cada tabla y figura de la tesis «Comparación y validación de estimadores causales clásicos, neuronales y generativos latentes sobre la mortalidad infantil en seis países de América Latina y el Caribe (DHS, 1986–1989)», con o sin acceso a los microdatos DHS.

## 1. Entorno

| Componente | Versión |
| --- | --- |
| Python | 3.14.8 (verificado en Windows AMD64 y en Linux x86_64) |
| Dependencias directas | `proyecto_final/requirements.txt`, con versiones exactas |
| Entorno completo congelado | `requirements-lock.txt`, salida de `pip freeze` del entorno verificado |
| Cómputo | CPU. La GPU no es necesaria; torch se instala en la variante CPU. |

```bash
cd proyecto_final
py -3.14 -m venv .venv                     # Linux/macOS: python3.14 -m venv .venv
.venv/Scripts/python -m pip install -r ../requirements-lock.txt
.venv/Scripts/python -m ipykernel install --user --name cdl-thesis --display-name "Python (cdl-thesis)"
```

Las semillas de cada etapa están en `SEMILLAS.md`.

`pyro-ppl==1.9.2` es una dependencia obligatoria desde el ajuste de B13: el CEVAE de la tesis es `pyro.contrib.cevae`. El CEVAE propio (`src/bloque_b/cevae.py`) y el multitratamiento vigente (`src/models/cevae_uncertainty.py`, cuaderno 06) se conservan como artefactos históricos y sus cifras están retiradas.

## 2. Datos

**Microdatos DHS (licencia).** Los archivos *Births Recode* (BR) de las encuestas DHS-I de Bolivia (1989), Brasil (1986), Colombia (1986), República Dominicana (1986), Guatemala (1987) y Perú (1986) **no se redistribuyen**, porque la licencia del DHS Program no lo permite. Para obtenerlos:

1. Registrarse en <https://dhsprogram.com/data/new-user-registration.cfm> y solicitar acceso a esas encuestas, describiendo el proyecto.
2. Descargar los BR en formato Stata y procesarlos con `src/data/downloader.py` y `src/data/organizer.py`, que generan `datasets/processed/<PAÍS>/<PAÍS>BR01.parquet`.
3. Construir la megacohorte con `python -m src.data.multicausal`, que genera `datasets/processed/multicausal_latin_america_highdim.parquet` (19.741 × 47).

Todo lo que contiene registros individuales (`datasets/raw/`, `datasets/processed/`, `*.parquet`, `*.dta`, pesos `*.pt`, etc.) está en `.gitignore`. Ningún archivo de datos aparece en la historia de git: se verificó con `git log --all` (ver `reportes_bloque_B/B16_repositorio_reproducible.md`).

**Datos sintéticos, sin licencia.** `src/bloque_b/sinteticos.py` genera, de forma **puramente aleatoria**, archivos con el mismo esquema que los BR de los seis países. No remuestrea ni ajusta registros reales. Con ellos la canalización del Bloque B corre de punta a punta, pero las cifras no tienen ningún significado.

```bash
cd proyecto_final
.venv/Scripts/python -m src.bloque_b.sinteticos --destino ../datos_sinteticos --n-madres 800
# PowerShell: $env:CDL_DATOS_DIR = "..\datos_sinteticos"    bash: export CDL_DATOS_DIR=../datos_sinteticos
.venv/Scripts/python scripts/bloque_b/b3_victora.py
```

Con `CDL_DATOS_DIR` definida, `src/bloque_b/datos.py` lee los BR desde esa carpeta y omite la verificación contra la megacohorte guardada. Las salidas van a `resultados_bloque_B/` y no deben subirse si provienen de datos sintéticos.

## 3. Orden de ejecución

| Paso | Qué | Comando |
| --- | --- | --- |
| 1 | Cuadernos 01 a 05 y 07 (análisis original; Bolivia y región). El 06 es histórico: sus cifras están retiradas y no hace falta ejecutarlo (B21) | Abrir en Jupyter con el kernel `Python (cdl-thesis)` y ejecutar en orden |
| 2 | Línea base del Bloque B (reproduce las cifras vigentes) | `python scripts/bloque_b/b1_referencia_linea_base.py ..` |
| 3 | Correcciones del Bloque B, en orden | `python scripts/bloque_b/b2_efecto_total.py`, luego `b3_victora.py`, `b4_diferencias.py`, `b5_un_hijo_por_madre.py`, `b6_robustez.py`, `b7_agua_inodoro.py`, `b8_b11_red.py B8` (y `B9`, `B10`, `B11`), `b12_tarnet_10_semillas.py`, `b13_cevae_pyro.py` (CEVAE de Pyro; no requiere ejecutar el histórico `b13_cevae_por_intervencion.py`), `b14_semisintetico.py` (por defecto `R = 20`; luego `--escenario4`), `b14_cevae_pyro.py`, `b12_c3_wls_corregido.py`, `b17_heterogeneidad_pais.py`, `b18_bolivia_cate_semillas.py`, `b19_cobertura_soporte.py` y `b21_antitetanica_no_sabe.py` |
| 4 | Tablas y figuras de la tesis | `python scripts/tablas/<tabla_o_figura>.py` (sección 4) |

Todos los comandos se corren desde `proyecto_final/` con el Python de `.venv`. En la consola de Windows conviene `PYTHONIOENCODING=utf-8`.

**Tiempos medidos en una CPU de 12 hilos lógicos (Windows):**

| Paso | Tiempo |
| --- | --- |
| B2 a B7 | < 3 min cada uno |
| B8 a B11 | ~1 min cada uno |
| B12 | ~10 min |
| B13, CEVAE de Pyro | ~1 h 40 min con 10 procesos de 1 hilo (12 lógicos) |
| B13, CEVAE propio (histórico) | ~1 h con 4 procesos en paralelo |
| B14, WLS y TARNet | ~1–2 h con 4 procesos en paralelo |
| B14, CEVAE de Pyro (R = 20) | ~1 h 47 min con 10 procesos de 1 hilo |
| B17 | < 5 s |
| B18 | ~1,5 min con 11 procesos de 1 hilo |

## 4. Qué script produce cada tabla y figura

La numeración corresponde a la versión final de la tesis (135 páginas).

| Tabla o figura (tesis) | Script | Fuente |
| --- | --- | --- |
| Tabla 3.1 | `scripts/tablas/tabla_3_1.py` | Cuaderno 01 |
| Tabla 3.2 | `scripts/tablas/tabla_3_2.py` | Cuaderno 04 |
| Figura 3.1 (DAG de Bolivia) | — | TikZ en el LaTeX del documento (`chapter03.tex`); no la genera el código |
| Tabla 3.3 | `scripts/tablas/tabla_3_3.py` | Cuaderno 04 |
| Tabla 3.4 | `scripts/tablas/tabla_3_4.py` | Cuaderno 02 |
| Tabla 3.5 | — | Reglas de comparación; texto, sin datos |
| Tabla 4.1 (clásicos y neuronales, Bolivia) | `scripts/tablas/tabla_4_1.py` (`--cuaderno` para filas clásicas) | Cuaderno 02 (clásicos) + B18 (TARNet y Dragonnet 10 semillas, unificado con Tabla 4.2) |
| Tabla 4.2 (CATE por estratos, Bolivia) | `scripts/tablas/tabla_4_2.py` (`--once` incluye semilla 21092026) | B18: 10 semillas de B12 |
| Tabla 5.1 | `scripts/tablas/tabla_5_1.py` | Cuaderno 04 |
| Figura 5.1 | `scripts/tablas/figura_5_1.py` | Cuaderno 04 |
| Tabla 5.2 (WLS Victora vs. ajuste común) | `scripts/tablas/tabla_5_2.py` (`--original` para la vigente) | B3 |
| Tabla 5.3 (controles por intervención) | `scripts/tablas/tabla_controles_por_intervencion.py` | B3 |
| Tabla 5.4 (cobertura ponderada y soporte común) | `scripts/tablas/tabla_5_3.py` | B19 (incluye agua e inodoro armonizados B7) |
| Tabla 5.5 (ordenamiento y tres familias) | `scripts/tablas/tabla_5_4.py` (`--sin-agua-inodoro` / `--con-8-armonizadas`) | B4 (B = 1.000; Holm m = 15 en principal de 6 y m = 28 en 8 armonizadas), B12 (TARNet corregida con máscara `m` en `cates()`) y B13 (CEVAE de Pyro) |
| Figura 5.2 | `scripts/tablas/figura_5_2.py` | Tabla 5.5 (`tabla_5_4.py`) |
| Tabla 5.6 (efecto total educación y alfabetización) | `scripts/tablas/tabla_efecto_total.py` | B2 |
| Tabla 5.7 (heterogeneidad por país) | `scripts/tablas/tabla_5_5.py` | B17 |
| Figura 5.3 | `scripts/tablas/figura_5_3.py` | B17 |
| Tabla 5.8 (RR, valores E, RV y cota B6) | `scripts/tablas/tabla_5_6.py` | B3, B6 y B7 |
| Figura 5.4 | `scripts/tablas/figura_5_4.py` | B3 |
| Tabla 5.9 (refutaciones WLS) | `scripts/tablas/tabla_5_7.py` | B3 |
| Tabla 5.10 (banco semisintético, 4 escenarios) | `scripts/tablas/tabla_banco_semisintetico.py` | B14 y B14 CEVAE de Pyro (`R = 20`) |
| Tabla 5.11 (veredicto por criterio C1–C6) | `scripts/tablas/tabla_5_8.py` | B3, B5, B12 (con C3 y C2 actualizados), B13 (Pyro) y B18 (Bolivia) |
| Figura A.1 | `scripts/tablas/figura_A_1.py` | B3 |
| Figura A.2 | `scripts/tablas/figura_A_2.py` | Cuaderno 04 |

**Cómo se ejecutan las tablas de los cuadernos.** Los scripts de las tablas que salen de los cuadernos 01–04, que el Bloque B no modifica, los corren con `scripts/tablas/ejecutar_cuaderno.py`. Ese script **copia el proyecto a una carpeta temporal** y ejecuta allí las celdas, para no sobrescribir ningún artefacto original de `datasets/processed/`.

**Dónde quedan las salidas.** Las tablas y figuras que producen los scripts van a `salidas_tablas/` (ignorada). Las cifras versionadas están en `resultados_bloque_B/`.

## 5. Correcciones del jurado (Bloque B)

Cada corrección tiene su commit en la rama `correcciones-bloque-B` y su reporte en `reportes_bloque_B/B<n>_*.md`. Cada reporte incluye la explicación, la revisión, los comandos, el tiempo de corrida, la tabla de antes y después, y las dependencias con otras correcciones.

## 6. Cómo crear un repositorio público limpio (documentado, no ejecutado)

Hacer público el repositorio lo decide y lo hace su dueño. Este repositorio **no debe publicarse tal cual**, porque su historia conserva los 3 pesos `.pt` (B0) y los diccionarios DHS (`.MAP`, `.FRQ`, `.FRW` y `*_labels.json`). La alternativa segura es **un repositorio nuevo, sin historia**, con una copia limpia del estado final.

1. Exportar el árbol del commit final, sin historia ni archivos ignorados, a una carpeta nueva:
   ```bash
   git archive --format=tar --prefix=cdl-publico/ correcciones-bloque-B | tar -x -C /ruta/destino
   ```
2. Quitar de esa copia lo que no debe publicarse:
   ```bash
   cd /ruta/destino/cdl-publico
   find proyecto_final/datasets -type f \( -iname "*.map" -o -iname "*.frq" -o -iname "*.frw" -o -name "*_labels.json" -o -name "*.pt" \) -delete
   rm -rf proyecto_final/datasets/processed            # metadatos de DHS y tablas antiguas
   ```
   Conservar `proyecto_final/datasets/README.md` y `proyecto_final/datasets/metadata/`, si su licencia lo permite. Revisar también `datasets_catalog.csv`, `surveys_metadata.json` y `urlslist_*.txt`, que vienen de la API del DHS.
3. Verificar que no quede ningún archivo de datos:
   ```bash
   find . -type f \( -iname "*.dta" -o -iname "*.parquet" -o -iname "*.pt" -o -iname "*.pkl" -o -iname "*.npy" -o -iname "*.zip" -o -iname "*.map" -o -iname "*.frq" -o -iname "*.frw" \)
   ```
   El resultado debe estar vacío.
4. Crear el repositorio nuevo con un solo commit inicial:
   ```bash
   git init -b main && git add . && git commit -m "Versión pública del código de la tesis (sin microdatos)"
   ```
   Crear el remoto **privado** en GitHub, revisar el contenido y solo después cambiar la visibilidad.
5. Verificar en el repositorio nuevo que la historia está limpia:
   ```bash
   git log --all --name-only --pretty=format: | sort -u | grep -iE "\.(dta|parquet|pt|pkl|npy|zip|map|frq|frw)$"
   ```
   El resultado debe estar vacío.

La canalización del repositorio público corre con los datos sintéticos de la sección 2, y con microdatos propios para quien tenga la licencia DHS.
