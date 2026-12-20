# Semillas del proyecto

Todas las fuentes de aleatoriedad del análisis, por etapa. Con las mismas semillas y las versiones exactas de `requirements-lock.txt` (Python 3.14.8, CPU), las cifras se reproducen: B1 lo verificó en Windows contra las salidas de Linux, con una diferencia de ±0,01 en dos cifras de la red.

| Etapa | Archivo | Semilla(s) | Qué controla |
| --- | --- | --- | --- |
| Calibración en Bolivia (1 semilla diagnóstica, cuaderno 03) | `notebooks/03_…ipynb` | 21092026 | Partición de scikit-learn y PyTorch (TARNet, Dragonnet) en corrida diagnóstica de 1 semilla; las Tablas 4.1 y 4.2 principales usan las 10 semillas de B18 |
| Fase regional (cuadernos 04 a 07) | `notebooks/04…07_…ipynb` | 42 | NumPy, PyTorch, particiones, bootstrap (B = 100 en el cuaderno 05; B = 200 en los valores E del cuaderno 07), placebo y submuestreo |
| CEVAE multisemilla vigente | `src/models/cevae_uncertainty.py` | 42, 123, 456, 789, 1011 | Reentrenamiento completo del CEVAE de educación |
| Refutación y valores E (Bloque B) | `src/bloque_b/refutacion.py` | 42 (`numpy.random.default_rng`) | Placebo (100), confusor N(0,1), submuestreo (50 × 80 %) y bootstrap de RR (200) |
| Bootstrap conjunto (B4 ajuste) | `scripts/bloque_b/b4_diferencias.py` | 42 (`numpy.random.RandomState`), B = 1.000 | Remuestreo de conglomerados `país_v001`; el primer B4 y el ordenamiento de B7 usaron B = 100 (superados) |
| Multi-Head TARNet, una corrida (B8 a B11) | `src/bloque_b/tarnet.py` | 42 | Inicialización, orden de los lotes, dropout y partición |
| Multi-Head TARNet final (B12) | `scripts/bloque_b/b12_tarnet_10_semillas.py` | 42, 123, 456, 789, 1011, 2024, 3033, 4044, 5055, 6066 | La original va primero; con la partición agrupada, cada semilla cambia también la partición |
| C4 de la red (B12) | ídem | placebo: permutación con `default_rng(42)` y entrenamiento con 42, 123 y 456; confusor: `default_rng(42)`; submuestras: `default_rng(42)` | |
| CEVAE por intervención (B13, propio; histórico, descartado) | `scripts/bloque_b/b13_cevae_por_intervencion.py` | las mismas 10 de B12 | Partición agrupada, inicialización y 20 muestras de inferencia |
| CEVAE de Pyro por intervención (ajuste de B13) | `scripts/bloque_b/b13_cevae_pyro.py` | las mismas 10 de B12: `pyro.set_rng_seed(s)` y `GroupShuffleSplit(random_state=s)` | Partición agrupada 70/30, inicialización, minilotes, muestreo del ELBO y 100 muestras de `ite`; 10 procesos de 1 hilo |
| Banco semisintético (B14 y escenario 4 del ajuste) | `scripts/bloque_b/b14_semisintetico.py` | simulación: 20261125 + r (r = 0…R−1, R = 20); estimadores: 42 | Tratamiento y desenlace simulados; entrenamiento de TARNet y CEVAE |
| Datos sintéticos (B16) | `src/bloque_b/sinteticos.py` | 12345 | Generación puramente aleatoria del esquema DHS |
| Comprobación contra Pyro (B14 ajuste) | `scripts/bloque_b/b14_comprobacion_pyro.py` | `pyro.set_rng_seed(42)`; nuestro CEVAE con 42; réplicas 20261125 + r (r = 0…4) | Primera comprobación con 30 épocas |
| Heterogeneidad por país (B17) | `scripts/bloque_b/b17_heterogeneidad_pais.py` | no aplica | WLS sin componente aleatorio |
| Tablas 4.1 (filas neuronales) y 4.2 de Bolivia con 10 semillas (B18) | `scripts/bloque_b/b18_bolivia_cate_semillas.py` | **21092026** (verificación contra cuaderno 03) y las 10 de B12: 42, 123, 456, 789, 1011, 2024, 3033, 4044, 5055, 6066 | `torch.manual_seed(s)` y `GroupShuffleSplit(random_state=s)` por `cluster_id`; `weight_decay = 5e-4` y `ReduceLROnPlateau`. Las cifras principales de Tablas 4.1, 4.2 y 5.11 usan las 10 semillas de B12 |
| CEVAE de Pyro en el banco (B14, actualización por ajuste de B13) | `scripts/bloque_b/b14_cevae_pyro.py` | simulación: 20261125 + r (r = 0…R−1, R = 20); `pyro.set_rng_seed(42)`; bootstrap del IC: el de `_boot_media` (42) | WLS y TARNet no se reentrenan: se reutilizan sus réplicas de B14 |
