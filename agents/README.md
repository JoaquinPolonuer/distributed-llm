# Inferencia distribuida en Macs · Estado al 13 de diciembre de 2026

**Ya corremos Qwen2.5-72B-Instruct a 4 bits en tres Macs por Wi-Fi.** Una cuarta Mac propone tokens para acelerar la generación. La mejor variante observada usó el drafter de 1.5B con anticipación. Falta medir si sumar un segundo drafter en esa misma Mac reduce el tiempo total de respuesta.

El objetivo es aprovechar la capacidad libre de las Macs de una oficina sin cables especiales. Hoy se procesa una consulta por vez. Para evaluar el producto también vamos a necesitar medir cuántas conversaciones simultáneas podemos sostener sin que cada persona espere demasiado.

## Qué hace cada Mac

Usamos MLX y modelos densos. En el **reparto A** hay 80 GB de memoria unificada en total. Cada equipo carga su parte en su propia memoria.

| Equipo | RAM | Trabajo en el reparto A |
|---|---:|---|
| M2 Pro · coordinadora | 16 GB | Coordina, procesa las capas 0–20 y elige el token final |
| M5 | 16 GB | Ejecuta el drafter completo |
| M4 Pro · segunda etapa | 24 GB | Procesa las capas 21–53 del 72B |
| M4 Pro · tercera etapa | 24 GB | Procesa las capas 54–79 del 72B |

Las activaciones pasan por la coordinadora entre etapas mediante SSH. En serie, la M5 intercambia los identificadores de los tokens una vez por tanda. En el **reparto B** tanto el 72B como el drafter se dividen entre las cuatro Macs. En la comparación inicial con 1.5B y K=4, A dio 4,85 tok/s y B dio 3,67. Distribuir el drafter agregó viajes de red por cada token propuesto.

**Para trabajar en el repo**, seguí el [README de instalación](../README.md). En las Macs remotas, mantené el clon de desarrollo separado de `~/distributed-llm/`. La coordinadora sincroniza ahí el código de ejecución y reutiliza los pesos guardados en `stages/`.

## Qué medimos

K es el máximo de tokens que propone el drafter por tanda. El 72B los verifica juntos y conserva el prefijo que coincide con los tokens que habría elegido por su cuenta (decodificación greedy). Si hay un error, lo corrige. Si acierta todos, puede agregar un token extra. La anticipación aprovecha esa espera para preparar posibles continuaciones, incluida la corrección o el token extra.

**Comparación en vivo con dos pedidos cortos**, una suma y una función de Python. Los 22 resultados de esta corrida coincidieron token por token con el control. La velocidad excluye el primer token. El tiempo por consulta incluye procesar el prompt y excluye cargar y calentar los modelos.

| Variante | Aceptación | tok/s | s/consulta |
|---|---:|---:|---:|
| 72B solo | — | 2,97 | 17,69 |
| 1.5B, K=4 en serie | 69,9 % | 4,50 | 13,02 |
| 1.5B, K=4 con hasta cinco ramas | 69,9 % | **6,75** | **9,90** |
| 14B, K=4 en serie | 83,6 % | 3,09 | 17,72 |
| 14B, K=8 en serie | 70,5 % | 3,49 | 16,70 |

- **Aceptación y velocidad.** Con K=4 el 14B ahorró tres verificaciones, pero proponer le llevó 6,73 s frente a 2,41 s del 1.5B entre ambos pedidos.
- **Variabilidad.** El 1.5B anticipó a tiempo 14 de 20 continuaciones. Parte de los 6,75 tok/s coincide con una verificación más rápida del 72B. En otra prueba de tres repeticiones, las ramas dieron 4,11 tok/s frente a 3,90 en serie. Tomar 6,75 como un resultado puntual.
- **Barrido aparte del 14B.** Las 28 respuestas de dos rondas coincidieron con el control. K=8 dio 4,03 tok/s en serie y 4,44 con una rama. El tiempo total fue similar, 15,29 y 15,42 s. K=12 pasó de 4,96 a 1,42 tok/s entre rondas. K=16 no ahorró más verificaciones que K=12.
- **Paralelismo tensorial.** Una capa sintética del tamaño del 72B tardó una mediana de 3,35 ms en la M2 Pro y 23,75 ms repartida con la M4 Pro por Wi-Fi. Una sola suma colectiva de 16 KiB tardó unos 10 ms y hacen falta dos por capa. Por ahora seguimos repartiendo capas completas.

## Próxima prueba · Cascada en la M5

El 0.5B o el 1.5B propone 2 o 4 tokens. El 14B los verifica localmente y arma una tanda de hasta 8 tokens para el 72B. Ambos drafters comparten la M5 y cada uno mantiene su caché KV. El intercambio interno queda en esa Mac.

**La cascada pasó cinco pruebas locales con modelos pequeños. La medición en las cuatro Macs sigue pendiente.** Las 28 consultas del barrido anterior incluyen el control y las variantes del 14B sin cascada.

La revisión `d66e058` incluye [el reparto A/B](../elastic/ab.py), [la verificación](../elastic/speculative.py), [las ramas](../elastic/ahead.py), [los resultados iniciales](../BENCHMARK.md) y [el gráfico de actividad](../benchmarks/ssd-python.svg). Las pruebas del 14B, el paralelismo tensorial y la cascada se desarrollaron después y siguen en la copia de la coordinadora. **El comando siguiente solo se puede ejecutar en una copia que incluya `elastic/cascade_bench.py`.**

Desde la coordinadora, con las cuatro Macs despiertas y conectadas por SSH, revisar las direcciones de `.cluster/hosts` en este orden (M5, M4 Pro con 33 capas, M4 Pro con 26 capas). Si cambió la red, actualizar también la entrada de la M5 en `.cluster/metal-compat`. Confirmar que los dos drafters entran en memoria junto con las cachés.

```sh
.venv/bin/python -u -m elastic.cascade_bench --k 8 --repeats 2 --output .cluster/cascade.jsonl
.venv/bin/python -m elastic.cascade_bench --report --output .cluster/cascade.jsonl
```

Si se corta la conexión, agregar `--resume` al primer comando. Comparar los segundos por consulta contra el 14B solo y el 1.5B solo con los mismos prompts, verificando que los tokens finales coincidan con el 72B. Registrar también los tok/s, la espera del drafter y el tiempo de verificación.

## Después de la cascada

El modo opcional [`adaptive`](../README.md#anticipación-adaptativa) ya está
disponible en `elastic.ssd` y `elastic.live`. Conserva el orden de capas del
drafter. Los [resultados del 1.5B con 0.5B](../BENCHMARK.md#anticipación-adaptativa-en-una-mac)
son locales. Falta contrastar `serial`, `branches` y `adaptive` en el reparto A
con el 72B y el 1.5B por Wi-Fi.

Probar consultas simultáneas con turnos entre etapas y agrupación continua de pedidos. Medir tiempo al primer token, pausa entre tokens por usuario y producción total del clúster. Si aumenta la demanda, evaluar grupos independientes de Macs y cómo redistribuir las capas cuando una máquina entra o sale. Estas pruebas todavía están pendientes.
