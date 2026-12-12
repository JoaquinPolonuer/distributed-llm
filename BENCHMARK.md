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
tardó algo más. No se midió la calidad general ni la generación especulativa.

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
