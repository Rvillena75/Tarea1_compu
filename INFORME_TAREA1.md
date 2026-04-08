# Tarea 1: Paralelismo Implícito y Task Parallelism

## IIC3533 Computación de Alto Rendimiento

### Resumen

En esta tarea se estudió el comportamiento de `sklearn.cluster.KMeans` al paralelizar por tareas independientes usando `multiprocessing.Pool`. Cada tarea corresponde a resolver el problema para un valor distinto de `k`, por lo que el patrón natural es `task parallelism`. El objetivo fue comparar una versión serial, una versión paralela sin limitar el paralelismo interno de BLAS/OpenMP y una versión paralela con `threadpool_limits`, además de analizar `speedup`, eficiencia, overhead y el efecto de variar simultáneamente el número de procesos `p` y el número de threads internos `t`.

El principal resultado experimental fue claro: cuando no se limita el threading interno, el rendimiento colapsa a partir de pocos procesos debido a oversubscription. En cambio, al fijar `t = 1`, el escalamiento mejora de forma importante. Para `N = 10 000`, la mejor configuración observada fue `p = 6, t = 1`, con un tiempo de `0.603 s`, frente a `1.350 s` de la versión serial de referencia.

Este informe responde todos los incisos del enunciado con los resultados actualmente ejecutados en este computador. Donde el enunciado exige comparar dos computadores o repetir el barrido completo para tamaños mayores, se deja explícito qué parte quedó pendiente y cómo reproducirla.

## 1. Configuración experimental

### 1.1 Hardware del computador utilizado

- CPU: Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz
- Cores físicos: 6
- Cores lógicos: 12
- Frecuencia nominal reportada: 2.60 GHz
- Entorno observado: máquina virtualizada

### 1.2 Software

- Python 3.12.3
- `numpy` 2.4.4
- `scikit-learn` 1.8.0
- `matplotlib` 3.10.6
- `threadpoolctl` 3.6.0

### 1.3 Metodología

Se usó el dataset sintético generado con:

```python
make_blobs(n_samples=N, centers=16, cluster_std=1.5, random_state=42)
```

y se resolvió `KMeans` para `k = 1, 2, ..., 16`, con `n_init = 10` y `random_state = 0`.

Se analizaron tres esquemas:

1. `kmeans.py`: referencia serial.
2. `kmeans_demo0.py`: `multiprocessing.Pool` sin limitar los threads internos.
3. `kmeans_demo1.py`: `multiprocessing.Pool` usando `threadpool_limits(limits=t)`.

Además, se preparó un runner reproducible (`src/run_experiments.py`) que:

- ejecuta los experimentos,
- guarda resultados crudos en JSON,
- genera resúmenes CSV,
- crea gráficos de `T(p)`, `S(p)`, `E(p)` y overhead,
- y redacta un reporte automático base.

## 2. Respuestas al enunciado

### (a) Número de cores físicos, lógicos y velocidad del procesador

El computador utilizado tiene 6 cores físicos y 12 cores lógicos, con frecuencia nominal de 2.60 GHz. La diferencia entre cores físicos y lógicos se debe a Hyper-Threading: cada core físico puede exponer dos hilos de hardware al sistema operativo. Esto importa porque el número de hilos lógicos fija el techo máximo razonable para `p * t`, aunque el mejor rendimiento no necesariamente se obtiene saturando todos los hilos disponibles.

### (b) Cómo `multiprocessing.Pool` crea los workers

En Linux, `multiprocessing` suele usar el método de creación `fork`. Eso significa que al crear un worker, el proceso hijo hereda el espacio de direcciones del proceso padre. La memoria no se copia físicamente de inmediato; se usa el mecanismo de copy-on-write. Mientras ni el padre ni el hijo modifiquen una página, ambos procesos comparten la misma memoria física.

En este contexto, el arreglo `X` generado por `make_blobs` ya existe en el proceso principal antes de crear el `Pool`. Bajo `fork`, los workers heredan ese arreglo y lo reutilizan sin necesidad de replicarlo completamente al inicio. Si se estuviera usando `spawn`, `X` tendría que serializarse y enviarse a cada worker, lo que incrementaría el costo de memoria y el tiempo de lanzamiento.

En consecuencia:

- con `fork`, `X` queda disponible para los workers a muy bajo costo inicial,
- con `spawn`, el costo de inicialización sería mayor,
- y en ambos casos el esquema sigue siendo de tareas independientes, porque cada worker procesa un valor distinto de `k`.

### (c) Backend de threading reportado por `threadpool_info()`

La salida observada reportó:

- OpenBLAS como backend BLAS para `numpy` y `scipy`,
- `libgomp` como implementación de OpenMP para `scikit-learn`.

Esto significa lo siguiente:

1. OpenBLAS implementa rutinas numéricas optimizadas de álgebra lineal y puede paralelizar internamente ciertas operaciones.
2. `libgomp` es la implementación GNU de OpenMP y permite que regiones paralelas dentro de bibliotecas nativas ejecuten múltiples threads.
3. `scikit-learn` puede combinar trabajo a nivel Python/proceso con paralelismo interno nativo.

Esto es crítico al usar `multiprocessing`, porque cada proceso del `Pool` puede, a su vez, lanzar varios threads internos. Si se usan `p` procesos y cada uno abre `t` threads internos, el sistema intenta ejecutar aproximadamente `p * t` hilos de cómputo. Cuando ese producto supera la capacidad efectiva de la máquina, aparece oversubscription.

### (d) Ejecución de `kmeans.py`, `kmeans_demo0.py` y `kmeans_demo1.py`

#### Resultados disponibles para `N = 10 000`

Tiempo serial de referencia:

- `T_s = 1.350 s`

Resultados de `demo0` sin limitar threads internos:

| p | Tiempo [s] |
|---:|---:|
| 1 | 1.358 |
| 2 | 1.247 |
| 3 | 5.842 |
| 4 | 7.521 |
| 5 | 7.491 |
| 6 | 7.914 |
| 7 | 8.501 |
| 8 | 9.170 |

Resultados de `demo1` con `threadpool_limits(limits=1)`:

| p | Tiempo [s] |
|---:|---:|
| 1 | 1.299 |
| 2 | 1.045 |
| 3 | 0.956 |
| 4 | 0.720 |
| 5 | 0.738 |
| 6 | 0.603 |
| 7 | 0.673 |
| 8 | 0.734 |

#### Resultados puntuales ya medidos para tamaños mayores

- `N = 100 000`, serial: `40.62 s`
- `N = 100 000`, `demo1` con `p = 8, t = 1`: `11.51 s`
- `N = 500 000`, `demo1` con `p = 8, t = 1`: `36.10 s`

#### Interpretación

`threadpool_limits` sirve para fijar el número máximo de threads internos que usarán OpenBLAS/OpenMP dentro de cada proceso. En esta tarea eso es esencial, porque si cada worker abre internamente 12 threads y además se crean varios procesos, el número total de hilos runnable crece muy rápido.

Eso es exactamente lo que muestran los resultados de `demo0`: con `p = 2` todavía hay una pequeña mejora, pero desde `p = 3` el tiempo crece bruscamente. En vez de acelerar, el programa empeora. La causa es oversubscription: el sistema operativo debe multiplexar demasiados hilos de ejecución compitiendo por los mismos cores, lo que introduce:

- cambios de contexto,
- pérdida de localidad de caché,
- mayor contención por memoria,
- y peor eficiencia global.

En `demo1`, al limitar `t = 1`, cada worker usa un solo thread interno. Así el paralelismo total pasa a estar controlado por `p`, y el comportamiento se vuelve mucho más razonable.

### (e) Cálculo de `S(p)` y `E(p)`

Se definieron:

$$
S(p) = \frac{T(1)}{T(p)}, \qquad E(p) = \frac{S(p)}{p}
$$

Para `N = 10 000`, usando `demo1`, se obtuvo:

| p | T(p) [s] | S(p) | E(p) |
|---:|---:|---:|---:|
| 1 | 1.299 | 1.000 | 1.000 |
| 2 | 1.045 | 1.244 | 0.622 |
| 3 | 0.956 | 1.360 | 0.453 |
| 4 | 0.720 | 1.805 | 0.451 |
| 5 | 0.738 | 1.760 | 0.352 |
| 6 | 0.603 | 2.155 | 0.359 |
| 7 | 0.673 | 1.930 | 0.276 |
| 8 | 0.734 | 1.771 | 0.221 |

La mejor aceleración observada fue para `p = 6`, con speedup de `2.155x`. El valor está lejos del ideal lineal, pero sigue mostrando una mejora concreta. La eficiencia cae a medida que aumenta `p`, como es esperable: el costo fijo de coordinación y sincronización pesa más, y el conjunto de tareas a ejecutar es pequeño (`16` valores de `k`).

Esto sugiere que el problema tiene paralelismo útil, pero no ilimitado. El máximo práctico aparece cerca del número de cores físicos, no del número de hilos lógicos.

### (f) Overhead `T_o(p)`

Se utilizó:

$$
T_o(p) = p \cdot T(p) - T(1)
$$

Para `N = 10 000`, con `demo1`, el overhead fue:

| p | Overhead [s] |
|---:|---:|
| 1 | 0.000 |
| 2 | 0.790 |
| 3 | 1.568 |
| 4 | 1.580 |
| 5 | 2.393 |
| 6 | 2.319 |
| 7 | 3.414 |
| 8 | 4.570 |

Las principales fuentes de overhead en este esquema son:

1. creación y coordinación del `Pool`,
2. planificación de tareas y sincronización entre procesos,
3. costos de inicialización de `KMeans` en cada worker,
4. competencia por memoria y cachés,
5. desequilibrio leve de carga entre tareas, porque distintos `k` no tienen exactamente el mismo costo.

Aunque el tiempo total mejora para ciertos `p`, el overhead total crece. Eso es normal: acelerar no implica que el costo paralelo desaparezca, sólo que la parte útil del trabajo compensa ese costo hasta cierto punto.

### (g) Experimentos variando simultáneamente `p` y `t`

Se ejecutó el barrido completo para `N = 10 000`, respetando `p * t <= 12` (número de cores lógicos). Los mejores resultados observados fueron:

| p | t | Tiempo [s] |
|---:|---:|---:|
| 6 | 1 | 0.603 |
| 7 | 1 | 0.673 |
| 5 | 2 | 0.675 |
| 10 | 1 | 0.713 |
| 6 | 2 | 0.716 |
| 4 | 1 | 0.720 |

La conclusión más importante del heatmap es que:

- las mejores configuraciones se concentran en `t = 1`,
- en general, aumentar `t` perjudica el rendimiento,
- y el mejor punto observado fue `p = 6, t = 1`.

Eso es coherente con la naturaleza del problema. Aquí ya existe paralelismo a nivel de procesos por valores de `k`; no conviene volver a paralelizar agresivamente dentro de cada worker. En otras palabras, para este caso conviene elegir un solo nivel de paralelismo dominante.

### (h) Comparación entre dos computadores

El enunciado exige repetir los experimentos en dos computadores distintos y comparar resultados. Esa parte no pudo cerrarse en este entorno porque sólo se dispone de una máquina.

Sin embargo, el código quedó preparado para repetir exactamente el mismo protocolo en un segundo computador. Lo esperable al comparar dos máquinas es observar diferencias debidas a:

- número de cores físicos,
- frecuencia sostenida bajo carga,
- ancho de banda de memoria,
- comportamiento del scheduler,
- tipo de BLAS/OpenMP disponible,
- y eventual virtualización.

En particular, una máquina con más cores físicos debería permitir un `p` óptimo mayor. También podría cambiar la severidad del oversubscription, dependiendo de cuántos hilos internos abra OpenBLAS por defecto y de la jerarquía de caché del procesador.

## 3. Discusión global

Los resultados permiten extraer tres conclusiones centrales:

1. El problema sí exhibe paralelismo natural por tareas, porque cada valor de `k` es independiente.
2. Ese paralelismo sólo se aprovecha correctamente si se controla el threading interno de las bibliotecas nativas.
3. Más paralelismo no siempre significa menor tiempo: al combinar procesos externos con threads internos sin control, el sistema entra en oversubscription y el rendimiento cae.

La lección práctica de la tarea es que, en presencia de paralelismo implícito dentro de bibliotecas numéricas, el diseño de una estrategia paralela no puede ignorar qué ocurre “debajo” de Python. `multiprocessing` por sí solo no garantiza mejor rendimiento; hay que coordinarlo con BLAS/OpenMP para evitar que dos niveles de paralelismo compitan entre sí.

## 4. Estado de completitud

Con lo ejecutado hasta ahora, el informe queda sólido para:

- responder conceptualmente todos los incisos,
- demostrar experimentalmente el fenómeno de oversubscription,
- justificar el uso de `threadpool_limits`,
- mostrar curvas y métricas completas para `N = 10 000`,
- y dejar automatizado el protocolo completo para seguir midiendo.

Lo que falta para cumplir literalmente todo el enunciado es:

1. repetir la batería completa para `N = 100 000` y `N = 500 000`,
2. correr el mismo runner en un segundo computador,
3. y comparar formalmente ambos equipos en el informe final.

## 5. Artefactos generados

Los resultados actuales quedaron almacenados en:

- `results_n10000/report.md`
- `results_n10000/demo_summary.csv`
- `results_n10000/sweep_summary.csv`
- `results_n10000/plots/times_n10000.png`
- `results_n10000/plots/scaling_n10000.png`
- `results_n10000/plots/overhead_n10000.png`
- `results_n10000/plots/sweep_n10000.png`

## 6. Reproducibilidad

Para repetir el flujo experimental:

```bash
python3 Tarea1_compu/src/run_experiments.py \
  --n-values 10000 100000 500000 \
  --max-workers 8 \
  --max-logical-cores 12 \
  --output-dir Tarea1_compu/results_full \
  --quiet
```

Si se desea sólo repetir el caso ya completado:

```bash
python3 Tarea1_compu/src/run_experiments.py \
  --n-values 10000 \
  --max-workers 8 \
  --max-logical-cores 12 \
  --output-dir Tarea1_compu/results_n10000 \
  --quiet
```

## 7. Conclusión

La paralelización por tareas de `KMeans` funciona bien sólo cuando se evita competir contra el paralelismo implícito de las bibliotecas numéricas. En esta máquina, `threadpool_limits(1)` transformó una implementación paralela ineficiente en una que sí entrega speedup medible, con un mejor punto en `p = 6, t = 1`. Por lo tanto, el resultado central de la tarea es que el rendimiento en aplicaciones científicas depende tanto del diseño explícito de la paralelización como de la interacción con el runtime numérico subyacente.
