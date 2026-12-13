# Tablero en vivo para el escenario

Muestra en una pantalla lo que pasa mientras el clúster responde:

- **Velocidad ahora** en tok/s y cuántas veces supera al 72B solo (2,97 tok/s medido el 13 de diciembre).
- **Tokens por segundo en los últimos 90 s**, con la línea del 72B solo como referencia.
- **Quién hace qué.** Una barra con las 80 capas del 72B coloreada por Mac, y una tarjeta por Mac
  con su rol y estado: en línea, cargando o fuera. Si una Mac sale, sus capas quedan rayadas en rojo.
- **Respuesta en curso.** Cada token del drafter aparece aceptado (verde) o rechazado (rojo tachado).
  La corrección o el token extra del 72B van con borde violeta. ⚡ marca las tandas que ya tenían
  una rama preparada.
- **Actividad por Mac en los últimos 12 s.** Macizo cuando calcula, rayado cuando el drafter
  adelanta ramas y una línea cuando espera la red. Abajo se listan las entradas y salidas.

El tablero no importa nada de `elastic/` ni de MLX. Solo lee un archivo JSONL que escribe
`elastic.telemetry`, así que corre en cualquier laptop con Python 3.12 y no frena la inferencia.

## Uso

En la coordinadora, en una terminal:

```bash
uv run --frozen python -u -m elastic.live --telemetry .cluster/live.jsonl
```

Sin prompt, lee un pedido por línea. Usa el reparto A, con el 1.5B y K=4 en modo `branches`. Si se
cae el drafter, el tablero lo marca fuera y el 72B solo repite esa respuesta desde el principio.
El texto final es el mismo porque la verificación es greedy. Si se cae una Mac con capas del 72B,
el tablero muestra esas capas sin Mac y el programa termina.

En otra terminal:

```bash
uv run --frozen python -m dashboard --open
```

Abre <http://localhost:8765>. Con `--host 0.0.0.0` se puede abrir desde otra computadora de la
red, por ejemplo la del proyector. Ese modo muestra los prompts y las respuestas a cualquiera
de la misma red.

### Plan B si falla el Wi-Fi

Grabá un ensayo con `elastic.live` usando su propio archivo, por ejemplo
`--telemetry .cluster/ensayo.jsonl`. En el escenario podés repetirlo a su ritmo original:

```bash
uv run --frozen python -m dashboard --replay .cluster/ensayo.jsonl --loop
```

Las pausas de más de 3 s, como la carga de los modelos, se acortan. La insignia dice **Repetición**. `--demo` genera datos simulados para probar la pantalla sin
el clúster, con la insignia **Simulado**. No lo uses para mostrar resultados.

## Formato de eventos (versión 1)

Una línea JSON por evento. Todos llevan `v` igual a 1, `t` en segundos Unix y `type`. Los
tipos desconocidos se ignoran, así que se pueden agregar sin romper pantallas viejas. Las líneas
inválidas se cuentan y se ignoran. Al pasar el mouse sobre la insignia se ve cuántas hubo.

| `type` | Campos |
|---|---|
| `session` | ninguno. Lo escribe cada corrida de `elastic.live` y limpia el tablero, así que varias corridas pueden compartir archivo |
| `node` | `node` (id estable), `status` (`joining`, `up`, `down`), `role` (`coordinator`, `target`, `drafter`), `label`, `layers` (`[inicio, fin)` o `null`) |
| `request_start` | `request`, `prompt`, `k`, `mode`, `model`, `prompt_tokens` |
| `step` | `request`, `phase` (`prefill` o `decode`), `draft` (textos propuestos), `accepted`, `committed` (textos emitidos), `prefetched`, `draft_s`, `verify_s`, `activity` |
| `request_end` | `request`, `tokens`, `decode_s`, `total_s`, `tps` |

En `step`, los primeros `accepted` elementos de `committed` coinciden con `draft`. El resto es
la corrección o el token extra del 72B. Cada intervalo de `activity` tiene `node`, `kind`
(`target`, `draft`, `ahead`, `io`), `start` y `end` en segundos Unix.

`elastic.speculative.decode` acepta `on_step`, un observador que recibe cada tanda verificada.
`Telemetry.on_step` lo convierte a este formato. `elastic.ssd` y la cascada pueden usar el mismo
observador sin cambiar el tablero.

El texto de `committed` sale de decodificar la respuesta acumulada. Así se ven bien los caracteres
que ocupan dos tokens, como `¿` o las tildes. Los tokens rechazados se decodifican de a uno.

A diferencia de `--metrics`, este archivo **guarda el texto** de los prompts y las respuestas. Por
eso queda en `.cluster/`, fuera de Git.

## Diseño

```
elastic.live ──► elastic.telemetry ──► .cluster/live.jsonl
                                              │
dashboard.sources (follow · replay · simulate)┘
        │ líneas
dashboard.events (valida) ──► dashboard.state.Dashboard (reductor puro)
        │ snapshot JSON
dashboard.server ──► /api/stream (SSE, 5 por segundo) ──► static/app.js
```

- `state.Dashboard` no lee el reloj ni hace I/O, así que las pruebas son deterministas.
- El servidor envía el estado completo en cada mensaje. Una pestaña nueva o recargada queda al día
  enseguida, y la velocidad baja a cero sola cuando no llegan tokens.
- No hay dependencias ni recursos externos. La página funciona sin internet.
- Colores: una paleta categórica validada para daltonismo identifica a cada Mac siempre con el
  mismo color. Verde y rojo indican estado y siempre van con texto o tachado.

## Ideas tomadas de otros proyectos

- [Petals health monitor](https://github.com/petals-infra/health.petals.dev): una fila por
  servidor con los bloques que cubre y su estado. De ahí sale la barra de capas y el aviso de
  capas sin Mac.
- [exo](https://github.com/exo-explore/exo): vista del clúster con cada dispositivo y lo que tiene
  cargado. De ahí salen las tarjetas por Mac.
- [Speculative Decoding, Visualized](https://adaptive-ml.github.io/blog-assets/speculative-decoding/blog/):
  verde para lo aceptado y rojo para lo rechazado, con un corte en el primer error.
- El gráfico de actividad de `benchmarks/ssd-python.svg`, ahora en vivo.

## Pruebas

```bash
uv run --frozen python -m unittest tests.test_dashboard
```

No necesitan MLX ni Apple Silicon.
