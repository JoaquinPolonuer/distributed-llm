# Prueba de inferencia en cuatro Macs · 12 de diciembre de 2026

La mayor parte del tiempo de generación se fue en calcular las capas.
El transporte de activaciones y la conversión de tensores consumieron
**el 31,6 % del tiempo posterior al primer token** entre las cuatro consultas.
Hay margen para reducir la latencia. Para saber cuánto cambiaría con
Ethernet hace falta repetir la prueba con cable.

## Comparación de modelos

Se corrió `./compare` una vez, con los pesos ya descargados, cuatro etapas
por consulta, cachés KV nuevas, generación greedy y un límite de 64 tokens.
Se usaron la plantilla y el tokenizador propios de cada modelo. Los tiempos
de carga incluyen comprobar y sincronizar los archivos e iniciar los procesos.

| Modelo y tarea | Carga | Primer token tras carga | Tokens emitidos | Tokens/s después del primero | Transporte por token | Total del comando |
|---|---:|---:|---:|---:|---:|---:|
| Qwen2.5 72B 4 bits · suma | 23,12 s | 8,00 s | 39 | 2,72 | 105 ms | 47,50 s |
| Gemma 4 31B 8 bits · suma | 19,04 s | 8,89 s | 29 | 2,80 | 67 ms | 41,34 s |
| Qwen2.5 72B 4 bits · Python | 21,53 s | 7,53 s | 41 | 2,54 | 139 ms | 47,14 s |
| Gemma 4 31B 8 bits · Python | 19,84 s | 4,08 s | 55 | 2,91 | 130 ms | 48,38 s |

Ambos respondieron 80 GB y generaron una función que quita duplicados sin
cambiar el orden. Cada función pasó siete casos, incluidas listas vacías,
negativos y repeticiones. La muestra es chica y los tokenizadores difieren.
Gemma emitió más tokens por segundo, aunque en Python el comando completo
tardó algo más. Esta primera comparación usó decodificación greedy y dos
tareas cortas. La prueba con drafters se detalla al final.

## Dónde se va el tiempo

Promedios sobre 78 pasos de generación de Qwen y 82 de Gemma, sin el primer
token. Cada Mac mide localmente la duración de su cálculo sincronizado.
La coordinadora resta ese valor al tiempo de ida y vuelta. La diferencia
incluye red, SSH, serialización, conversión y esperas entre procesos.

| Etapa | Capas Qwen / Gemma | Cómputo Qwen / Gemma | Transporte Qwen / Gemma |
|---|---:|---:|---:|
| 0 · M2 Pro 16 GB | 13 / 12 | 40 / 40 ms | Local |
| 1 · M5 16 GB | 18 / 17 | 94 / 103 ms | 32 / 39 ms |
| 2 · M4 Pro 24 GB | 30 / 24 | 75 / 65 ms | 41 / 31 ms |
| 3 · M4 Pro 24 GB | 19 / 7 | 45 / 21 ms | 49 / 39 ms |

La etapa 1, que usó la ruta de compatibilidad de Metal sin NAX, fue la
más lenta en cómputo. El reparto de capas, la carga del equipo y la
configuración de Metal variaron entre equipos. La prueba no aísla el efecto
de cada factor. Las filas excluyen la proyección final y la salida de texto.

## Wi-Fi local

Todas las conexiones usaron la interfaz Wi-Fi. Después de las descargas se
midieron 40 viajes por sesión SSH persistente para cada tamaño y 16 MiB en
cada dirección para el caudal. El ping se repitió al terminar la inferencia
con 20 paquetes por enlace, sin pérdidas en esa ronda.

| Etapa | Ping medio / máximo | Caudal ida / vuelta | Mediana SSH 16 KiB | Mediana SSH 10,5 KiB |
|---|---:|---:|---:|---:|
| 1 | 14 / 79 ms | 21 / 24 Mbit/s | 11,2 ms | 12,0 ms |
| 2 | 37 / 141 ms | 34 / 135 Mbit/s | 12,6 ms | 11,2 ms |
| 3 | 49 / 155 ms | 31 / 18 Mbit/s | 18,1 ms | 12,0 ms |

Cada token requiere tres viajes en serie. Las activaciones suman 96 KiB
por token en Qwen y 63 KiB en Gemma, unos 2,1 y 1,5 Mbit/s de carga útil
agregada al ritmo observado. El caudal medio alcanza para la generación.
Las demoras variables pesan más en las consultas cortas. El percentil 95
del transporte acumulado por token fue 266 ms en Qwen y 202 ms en Gemma.
La carga inicial de pesos y los prompts largos tienen otras necesidades de
ancho de banda.

Para repetir, ver [las instrucciones de medición](README.md#medir-red-y-cómputo).

## Qwen2.5 72B con drafter dedicado o distribuido

En A, las tres Macs con el 72B ejecutaron 21, 33 y 26 capas. La M5 quedó
dedicada a proponer tokens. El primer intento con 21, 40 y 19 capas agotó
la memoria de la tercera Mac durante el calentamiento. Mover siete capas a
la última Mac permitió completar las pruebas. En B, las cuatro Macs
ejecutaron 13, 18, 30 y 19 capas del 72B y cada una alojó un cuarto de
un único drafter. Los tres modelos son Qwen2.5 Instruct densos de 4 bits.

Cada configuración se calentó y luego se midió una vez por prompt, con
los mismos dos pedidos de suma y Python, selección greedy y hasta 48 tokens.
El control de B se corrió dos veces al reanudar después de una desconexión
SSH. Se combinaron las dos mediciones completas del control. Se descartaron
el calentamiento interrumpido y la prueba corta durante la descarga.

K es el máximo de tokens propuestos en una tanda. La tasa de aceptación
divide el total de propuestas aceptadas por todas las propuestas. Para
calcular tokens/s se sumaron los tokens posteriores al primero y se dividió
por el tiempo de generación acumulado. Los segundos por consulta incluyen
procesar el prompt y excluyen preparar e iniciar las etapas.

| Drafter | K | Aceptación en A y B | A tok/s | B tok/s | A s/consulta | B s/consulta |
|---|---:|---:|---:|---:|---:|---:|
| Sin drafter | — | — | 3,52 | 2,10 | 16,53 | 23,03 |
| 0.5B | 2 | 48/62 (77,4 %) | 3,77 | 3,25 | 16,00 | 17,15 |
| 0.5B | 4 | 56/90 (62,2 %) | 3,99 | 3,22 | 13,95 | 17,65 |
| 1.5B | 2 | 49/60 (81,7 %) | 4,18 | 3,67 | 13,49 | 15,62 |
| 1.5B | 4 | 58/83 (69,9 %) | **4,85** | 3,67 | **12,54** | 15,89 |

Las 22 respuestas medidas coincidieron token por token con el control de su
prompt, incluidos los tokens de fin. Se emitieron 39 tokens para la suma
y 41 para Python. El drafter dedicado de 1.5B con K = 4 mejoró la velocidad
de generación un 38 % frente al control A y redujo un 24 % el tiempo medio
por consulta. Es un resultado preliminar para estos dos prompts y esta red.

### Qué explica la diferencia

Para cada tamaño y K, las dos arquitecturas aceptaron exactamente los
mismos prefijos en cada tanda. Con el 1.5B y K = 4 se hicieron 22 pasadas
de verificación entre los dos prompts. Con K = 2 subió el porcentaje de
aceptación y se necesitaron 30 pasadas. En A, eso llevó la verificación
de 13,45 a 16,01 segundos en total.

| 1.5B con K = 4, tiempo acumulado de generación | A | B |
|---|---:|---:|
| Generar propuestas | 2,62 s | 7,35 s |
| Transporte y espera incluidos en las propuestas | 1,42 s | 4,95 s |
| Verificar con el 72B | 13,45 s | 13,88 s |
| Transporte y espera incluidos en la verificación | 3,88 s | 4,10 s |

El drafter repartido tardó 4,73 s más en proponer. Unos 3,53 s de esa
diferencia corresponden a transporte y esperas. La estimación incluye
serialización, copias, SSH y planificación de procesos. Para aislar el
efecto del Wi-Fi habría que repetir la prueba por cable. El control B
varió de 2,03 a 2,18 tok/s entre sesiones. La carga de cada Mac y el
reparto de las capas del 72B también influyen.

Para repetir la prueba y generar el resumen, ver
[decodificación especulativa](README.md#decodificación-especulativa-con-qwen25).

## Adelantar trabajo durante la verificación

**La Mac dedicada acertó a tiempo 42 de las 60 tandas siguientes.** El 72B
pasó menos tiempo esperando al drafter. La velocidad de generación acumulada
mejoró un 5,4 %, aunque la mejora por consulta fue irregular.

Usamos el reparto A, el 1.5B dedicado, K = 4 y los mismos dos prompts.
Alternamos el orden de los tres métodos en tres repeticiones por prompt.
Las 18 respuestas coincidieron token por token con los dos controles del
72B solo. En cada método se aceptaron 174 de 249 propuestas. El acierto
de una rama mide otra cosa, si la continuación correcta estaba lista
cuando terminaba la verificación.

| Método | Listas a tiempo | Espera de la Mac del drafter | Generación tok/s | Tiempo medio por consulta |
|---|---:|---:|---:|---:|
| En serie | 0/60 | 86,6 % | 3,90 | 17,85 s |
| Una rama | 30/60 | 82,6 % | 3,86 | 18,72 s |
| Hasta cinco ramas | 42/60 | 66,7 % | 4,11 | 19,49 s |

De los 42 aciertos, 30 anticiparon que se aceptarían los cuatro tokens.
Las otras 12 ramas acertaron la corrección después de aceptar cero, dos
o tres tokens. Ninguna de las 42 llegó tarde. El tiempo acumulado que
la generación tuvo que esperar al drafter bajó de 8,04 a 2,95 s. La
verificación acumulada del 72B pasó de 51,89 a 53,92 s.

Se conservaron todas las mediciones. El tiempo previo a la generación
posterior al primer token varió entre 4 y 28 s. Incluye el procesamiento
del prompt en ambos modelos y ocurre antes de adelantar trabajo.
La variante de cinco ramas superó a la serie en velocidad de generación
en dos de seis comparaciones individuales. Con esta variación y dos prompts
todavía no se puede afirmar que acelere una consulta típica.

![Actividad de las cuatro Macs en la primera repetición de Python](benchmarks/ssd-python.svg)

En el gráfico, la última fila de cada grupo muestra el trabajo del 1.5B.
La espera es la fracción de la generación sin actividad ni comunicación
registradas para esa consulta. No se midió el porcentaje de uso físico
de la GPU. [Cómo repetir la medición](README.md#adelantar-la-próxima-tanda-en-la-mac-dedicada).

## Anticipación adaptativa en una Mac

El 13 de diciembre de 2026 comparamos Qwen2.5-1.5B como modelo principal y
Qwen2.5-0.5B como drafter, ambos a 4 bits. Una sola GPU ejecutó tres etapas
del modelo principal y un proceso auxiliar. Cada método respondió ocho
prompts tres veces, con hasta 32 tokens. Las siete variantes de las dos
rondas conservaron los IDs de referencia en las 336 ejecuciones.

| Modo con K=4 | Sin pausa, ms/consulta | Con pausa, ms/consulta | Con pausa, tok/s |
|---|---:|---:|---:|
| `serial` | **269,2** | 672,0 | 48,6 |
| `branches` | 725,9 | 779,5 | 40,8 |
| `adaptive` | 300,7 | **581,8** | **55,9** |

Con una pausa artificial de 30 ms por pasada de generación del verificador,
`adaptive` redujo el tiempo medio un **25,4%** frente a `branches` y un
**13,4%** frente a `serial`. La velocidad después del primer token aumentó
un **37%** frente a `branches`. Sin pausa, la mejor opción local fue el 1.5B
en un solo proceso, con 214,6 ms por consulta. La pausa permite estudiar
el solapamiento de trabajo. La medición del 72B en cuatro Macs queda pendiente.

[Resultados completos, controles y reproducción local](benchmarks/mezcla-local.md) ·
[Comparación en las cuatro Macs](README.md#anticipación-adaptativa)
