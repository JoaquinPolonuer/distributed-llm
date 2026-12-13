# Cambios de capas, anticipación y búsqueda evolutiva en una Mac

**La mejor opción en local fue el 1.5B en un proceso, con 214,6 ms por consulta.** La combinación de los tres cambios redujo un 56,7% la latencia frente a las cinco ramas fijas, pero tardó un 46,5% más que el modelo solo. En la prueba de espera artificial, las ramas adaptativas con K=4 y las capas originales fueron la mejor opción entre las que usaban tres etapas. El 1.5B reprodujo los mismos tokens en las 336 ejecuciones medidas.

La señal más clara está en el trabajo adelantado. Sin agregar espera, la variante adaptativa con K=4 usó 0 de 133 ramas preparadas. Con espera usó 60 de 297 y bajó la media un 13,4% frente al asistente en serie y un 25,4% frente al de cinco ramas fijas. En ambas comparaciones ganó las 24 consultas pareadas de esa segunda ronda. En cambio, modificar las capas del asistente incrementó el tiempo un 7,3% y un 21,0%, respectivamente, frente a conservar el mismo resto de parámetros.

La búsqueda solo exploró ocho variantes mutadas. Para una nueva corrida conviene incluir también las capas originales y la opción de desactivar la anticipación. La variante que logra más aciertos de rama puede requerir más pasadas del objetivo y consumir más tiempo. Optimizar la latencia de la consulta completa permite medir ese costo.

## Alcance

Prueba exploratoria del 13 de diciembre de 2026 con MLX. Se usó una sola GPU. La coordinadora y dos procesos adicionales ejecutaron Qwen2.5-1.5B-Instruct a 4 bits con un reparto de 7, 12 y 9 capas. Un cuarto proceso ejecutó el asistente Qwen2.5-0.5B-Instruct a 4 bits. También se midió el 1.5B completo en el proceso coordinador. Se usaron canales locales entre procesos y una consulta a la vez.

## Diseño

Se compararon siete variantes con los modelos cargados, calentamiento previo, orden rotativo, tres repeticiones de ocho prompts de prueba y hasta 32 tokens por respuesta. Se incluyeron los dos prompts históricos de suma y Python, además de lógica, SQL, explicación, JSON, relato y una serie numérica. Se verificaron las secuencias completas de IDs, incluido el fin de generación si apareció. Se midió fidelidad al modelo de referencia. Las pruebas no puntúan la calidad de su respuesta.

- **Un proceso** y **tres etapas** miden el costo local de dividir el modelo con generación greedy.
- **Serie** y **hasta cinco ramas** usan el código original con K=4. La segunda variante recoge las ramas juntas al terminar. Un acierto puede incluir una rama por la que hubo que esperar.
- **Ramas adaptativas** usa el mismo K=4, pero entrega las ramas individualmente. El presupuesto es el 80% de una media móvil del tiempo de verificación. Siempre se intenta la primera rama. Si el asistente sigue ocupado y falta una predicción lista, el modelo principal puede avanzar un token. Se registra un acierto solo cuando la continuación se utiliza.
- **Parámetros elegidos, capas originales** usa los parámetros de anticipación que ganó la búsqueda y mantiene el orden normal de capas. Esta comparación permite aislar el efecto de cambiar el recorrido.
- **Mezcla completa** añade la mutación de capas seleccionada en desarrollo. El modelo de referencia conserva todos sus pesos y su arquitectura.

Se probaron cuatro configuraciones iniciales y cuatro descendientes de las dos más rápidas. La selección usó únicamente tres prompts de desarrollo distintos de los de prueba y hasta 24 tokens por respuesta. Todas las candidatas de la búsqueda tenían una ruta modificada. El mínimo observado tardó 0,659 s en los tres prompts. Omite las capas 8 y 9, repite 10 y 11 con cachés independientes, propone hasta dos tokens, calcula hasta dos ramas y usa un presupuesto del 60%. Los índices empiezan en cero. La búsqueda costó 6,64 s por separado. No se incluyó en la latencia por consulta.

En la segunda condición se congeló la misma selección y se pidió una pausa de 30 ms al inicio de cada pasada de generación del modelo en tres etapas, también cuando avanzaba un token sin propuestas. No se agregó pausa al procesamiento del prompt, al asistente ni al control de un proceso. El temporizador del sistema puede exceder los 30 ms solicitados. Esta intervención aísla qué sucede cuando el verificador tarda más. No reproduce Wi-Fi, ni el reparto entre cuatro GPU, ni los tiempos del 72B.

## Reproducción

Desde la raíz del repo con las dependencias de `uv.lock` y copias locales de los modelos en las revisiones de `elastic.ab.DRAFTS`. El comando busca en `.cluster/models` y en la caché de Hugging Face. También acepta `--target` y `--draft`. Los nombres de salida deben estar libres para preservar los registros de cada ejecución.

```sh
.venv/bin/python -m elastic.bench_local --repeats 3 --tokens 32 --output .cluster/base-nueva.jsonl
.venv/bin/python -m elastic.bench_local --repeats 3 --tokens 32 --freeze .cluster/base-nueva.jsonl --delay-ms 30 --output .cluster/espera-nueva.jsonl
.venv/bin/python -m elastic.local_report .cluster/base-nueva.jsonl .cluster/espera-nueva.jsonl
```

La media, la mediana y el percentil 95 se calculan sobre tiempos completos, desde la configuración del recorrido hasta el cierre del trabajo pendiente. El primer token mide el tiempo hasta que el modelo principal decide su primer ID. La carga inicial, la tokenización y la búsqueda se contabilizan fuera de las consultas. Los archivos locales de esta corrida son `.cluster/mezcla-local-01.jsonl` y `.cluster/mezcla-local-espera-01.jsonl`.

## Espera agregada de 0 ms por pasada

24 consultas por método · 168 respuestas iguales al control.

| Método | Media ms | Mediana ms | P95 ms | Primer token ms | tok/s¹ | Aceptados | Aciertos de rama |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1.5B en un proceso | 214.6 | 222.3 | 237.9 | 42.4 | 168.4 | — | 0 |
| 1.5B en tres etapas | 241.2 | 249.1 | 265.3 | 44.5 | 147.4 | — | 0 |
| Asistente en serie, K=4 | 269.2 | 257.5 | 369.7 | 44.3 | 137.9 | 474/837 | 0 |
| Hasta cinco ramas, K=4 | 725.9 | 712.3 | 1074.9 | 44.2 | 43.5 | 474/837 | 105 |
| Ramas adaptativas, K=4 | 300.7 | 304.1 | 378.8 | 44.8 | 120.1 | 273/519 | 0 |
| Parámetros elegidos, capas originales | 292.9 | 280.5 | 382.1 | 44.9 | 124.2 | 263/423 | 0 |
| Mezcla completa | 314.4 | 325.7 | 398.0 | 44.2 | 113.5 | 222/468 | 0 |

- Frente a «Hasta cinco ramas, K=4», el tiempo medio de la mezcla varió -56.7%. Ganó en 24/24 consultas.
- Frente a «Asistente en serie, K=4», el tiempo medio de la mezcla varió +16.8%. Ganó en 4/24 consultas.
- Frente a «Parámetros elegidos, capas originales», el tiempo medio de la mezcla varió +7.3%. Ganó en 8/24 consultas.
- Frente a «1.5B en un proceso», el tiempo medio de la mezcla varió +46.5%. Ganó en 0/24 consultas.

## Espera agregada de 30 ms por pasada

24 consultas por método · 168 respuestas iguales al control.

| Método | Media ms | Mediana ms | P95 ms | Primer token ms | tok/s¹ | Aceptados | Aciertos de rama |
|---|---:|---:|---:|---:|---:|---:|---:|
| 1.5B en un proceso | 234.2 | 245.6 | 257.8 | 52.3 | 159.4 | — | 0 |
| 1.5B en tres etapas | 1549.7 | 1664.8 | 1718.8 | 47.6 | 19.3 | — | 0 |
| Asistente en serie, K=4 | 672.0 | 631.5 | 1026.7 | 57.7 | 48.6 | 474/837 | 0 |
| Hasta cinco ramas, K=4 | 779.5 | 760.5 | 1131.3 | 52.6 | 40.8 | 474/837 | 105 |
| Ramas adaptativas, K=4 | 581.8 | 559.0 | 867.5 | 47.9 | 55.9 | 473/836 | 60 |
| Parámetros elegidos, capas originales | 654.7 | 642.9 | 838.8 | 46.0 | 48.9 | 399/579 | 149 |
| Mezcla completa | 792.3 | 818.4 | 1008.0 | 45.9 | 39.7 | 345/675 | 104 |

- Frente a «Hasta cinco ramas, K=4», el tiempo medio de la mezcla varió +1.6%. Ganó en 11/24 consultas.
- Frente a «Asistente en serie, K=4», el tiempo medio de la mezcla varió +17.9%. Ganó en 3/24 consultas.
- Frente a «Parámetros elegidos, capas originales», el tiempo medio de la mezcla varió +21.0%. Ganó en 1/24 consultas.
- Frente a «1.5B en un proceso», el tiempo medio de la mezcla varió +238.2%. Ganó en 0/24 consultas.

¹ Tokens posteriores al primero por segundo de generación acumulada. La media incluye el procesamiento de la entrada y la interfaz entre procesos.
