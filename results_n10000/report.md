# Informe Automatizado - Tarea 1

## Estado

Este informe fue generado automáticamente a partir de los experimentos ejecutados en este computador.
La comparación solicitada entre dos computadores no puede completarse dentro de este workspace porque sólo hay acceso a una máquina.

## (a) Hardware del computador

- CPU: Intel(R) Core(TM) i7-9750H CPU @ 2.60GHz
- Cores físicos: 6
- Cores lógicos: 12
- Frecuencia reportada: 2600

## (b) Cómo crea workers `multiprocessing.Pool`

- En Linux el método por defecto suele ser `fork`, por lo que el proceso hijo hereda el espacio de direcciones del padre mediante copy-on-write.
- Bajo `fork`, el arreglo `X` se comparte lógicamente al crear los workers y sólo se copiaría físicamente si algún proceso lo modifica.
- Bajo `spawn` el arreglo debe serializarse y reenviarse al worker, por lo que el costo de memoria y lanzamiento es mayor.

## (c) Backend de threading observado

- `blas` / `openblas` via `libscipy_openblas` con 12 threads.
- `blas` / `openblas` via `libscipy_openblas` con 12 threads.
- `openmp` / `openmp` via `libgomp` con 12 threads.
- `numpy` y `scipy` usan OpenBLAS para BLAS/LAPACK, mientras `scikit-learn` también puede usar OpenMP (`libgomp`) para regiones paralelas.
- Esto es relevante porque un `Pool` de procesos más threads internos por proceso puede causar oversubscription.

## (d) Efecto de `threadpool_limits` y oversubscription

- N=10,000: `demo1` pasa de 1.30s con p=1 a 0.60s con p=6.
- N=10,000: el mejor `demo0` tomó 1.25s con p=2, útil para comparar el efecto de limitar threads.
- `threadpool_limits` fuerza un número acotado de threads internos en BLAS/OpenMP por proceso.
- Sin ese límite, cada worker puede abrir muchos threads internos; si `p * t` excede los cores disponibles se produce oversubscription y aparecen más cambios de contexto, contención de caché y menor throughput.

## (e) Speedup y eficiencia

- N=10,000: speedup máximo 2.15x con p=6; eficiencia asociada 0.36.
- Los gráficos `scaling_n*.png` comparan T(p), S(p) y E(p) contra la curva ideal.

## (f) Overhead

- N=10,000: overhead promedio 2.08s.
- Las principales fuentes de overhead son creación/sincronización de procesos, scheduling del pool, serialización si se usa `spawn`, competencia por memoria y pérdida de localidad.

## (g) Barrido simultáneo de workers y threads

- N=10,000: mejor combinación observada (p=6, t=1) con 0.60s.
- Los heatmaps `sweep_n*.png` muestran cuándo la suma `p*t` deja de ser conveniente.

## (h) Comparación entre dos computadores

- Falta ejecutar este mismo runner en un segundo computador para completar la comparación pedida por el enunciado.
- El experimento ya queda parametrizado y reproducible; basta copiar el directorio, instalar dependencias y correr el mismo comando.

## Artefactos generados

- `plots/times_n*.png`: comparación serial vs demo0 vs demo1.
- `plots/scaling_n*.png`: T(p), S(p), E(p) para `demo1`.
- `plots/overhead_n*.png`: overhead `To(p)=p*T(p)-T(1)`.
- `plots/sweep_n*.png`: heatmaps de tiempos para el barrido (p, t).
