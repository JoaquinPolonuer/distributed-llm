# Tablero en vivo para el escenario

Muestra en una pantalla lo que pasa mientras el clúster responde:

- **Velocidad ahora** en tok/s y cuántas veces supera al 72B solo (2,97 tok/s medido el 13 de diciembre).
- **Tokens por segundo en los últimos 90 s**, con la línea del 72B solo como referencia.
- **Quién hace qué.** Una barra con las 80 capas del 72B coloreada por Mac, y una tarjeta por Mac
  con su rol y estado: en línea, cargando o fuera. Si una Mac sale, sus capas quedan rayadas en rojo.
- **Respuesta en curso.** Cada token del drafter aparece aceptado (verde) o rechazado (rojo tachado).
  La corrección o el token extra del 72B van con borde violeta. ⚡ marca las tandas que ya tenían
  una rama preparada.
- **Recibo de cada respuesta.** Al terminar una respuesta aparece debajo un recibo con qué Macs la
  sirvieron y con qué capas, la aceptación del drafter, la energía en joules y tokens por joule, los
  bytes que salieron de la oficina, el equipo al que se le cargó y cuántos créditos. Una línea chica
  compara la luz con lo que costaría por API. Ver [Recibos](#recibos).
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

Para que los recibos midan energía y red en lugar de estimarlas, en una tercera terminal:

```bash
uv run --frozen python -m elastic.meter --telemetry .cluster/live.jsonl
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
| `request_start` | `request`, `prompt`, `k`, `mode`, `model`, `prompt_tokens`, `team` (opcional) |
| `step` | `request`, `phase` (`prefill` o `decode`), `draft` (textos propuestos), `accepted`, `committed` (textos emitidos), `prefetched`, `draft_s`, `verify_s`, `activity` |
| `request_end` | `request`, `tokens`, `decode_s`, `total_s`, `tps` |
| `power` | `node`, `watts` (potencia del chip), `source` (`macmon`, `powermetrics`). Lo escribe `elastic.meter` |
| `egress` | `node`, `connections`, `external` (pares fuera de la LAN), `source`. Lo escribe `elastic.meter` |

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

## Recibos

`dashboard.receipt.ReceiptBook` arma un recibo por respuesta con los mismos eventos. Es puro como
`Dashboard`, así que se prueba sin reloj ni red. Las Macs que sirvieron son las que estaban en línea
al empezar más las que aparecen en la actividad.

| Línea | De dónde sale | Si falta el dato |
|---|---|---|
| Costo de cómputo | Energía de cada Mac por `Tariff.usd_per_kwh`, total y por Mac, al lado del mismo modelo por API | Hereda la etiqueta de la energía |
| Energía | Promedio de las muestras `power` de cada Mac durante la respuesta por su duración | Se estima con 30 W mientras calcula y 5 W mientras espera, y dice **estimada** |
| Salió de la oficina | Chequeos `egress` de cada Mac durante la respuesta, con 6 s de margen | Dice **supuesto**. Si hay una conexión fuera de la LAN muestra cuál y no dice 0 bytes |
| Cargado a | `team` del pedido. En `elastic.live`, `--team` o un pedido que empieza con `@equipo` | El equipo de `--team` del tablero, `General` por defecto |
| Créditos | 1 por token generado y 0,1 por token del prompt | |
| Luz y APIs | `Tariff.usd_per_kwh` (`--kwh-price`, 0,15 por defecto) y la tabla `PRICES` | |

`PRICES` tiene la fuente y la fecha de cada precio (13 de diciembre de 2026): Qwen2.5-72B en
OpenRouter US$ 0,36 / 0,40 por millón de tokens de entrada y salida, Claude Haiku 5.5 0,10 / 0,50,
Sonnet 5.5 2 / 10 y Opus 5.5 4 / 20. Message Batches de Claude cobra la mitad. Claude es otro modelo,
así que se muestra como referencia de una API comparable, no como el mismo servicio. La luz no
incluye el costo de las Macs porque la empresa ya las tiene.

La huella es un SHA-256 corto del contenido. Sirve para reconocer un recibo, no prueba quién lo hizo.
`/api/receipts` devuelve los últimos 20 recibos en JSON.

`elastic.meter` corre aparte y agrega `power` y `egress` al mismo archivo, así no frena la
inferencia. Para la energía usa [macmon](https://github.com/vladkens/macmon), que no necesita sudo
(`brew install macmon`). Si no está, prueba `sudo -n powermetrics`, que necesita una regla en sudoers.
Para la red, cada 5 s corre `lsof` sobre los procesos `python -m elastic.*`, `ssh` y `sshd` de cada Mac.
lsof ve conexiones abiertas, no bytes, y una conexión más corta que el intervalo puede pasar entre
dos chequeos. Las direcciones privadas, de loopback y link-local cuentan como LAN. Una VPN como
Tailscale (100.64.0.0/10) cuenta como fuera.

## Diseño

```
elastic.live  ──► elastic.telemetry ──┐
elastic.meter ──► power · egress ─────┴──► .cluster/live.jsonl
                                              │
dashboard.sources (follow · replay · simulate)┘
        │ líneas
dashboard.events (valida) ──► dashboard.state.Dashboard (reductor puro)
        │                              └──► dashboard.receipt.ReceiptBook (recibos)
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
- [Inferock Bench](https://www.producthunt.com/p/inferock/inferock-bench): un recibo independiente
  por cada llamada a una API. De ahí sale la idea del recibo con huella.
- [Intelligence per Watt](https://hazyresearch.stanford.edu/blog/2025-11-11-ipw) (Stanford): medir
  tokens por joule además de tokens por segundo.
- [macmon](https://github.com/vladkens/macmon): potencia de Apple Silicon sin sudo.

## Pruebas

```bash
uv run --frozen python -m unittest tests.test_dashboard tests.test_receipt
```

No necesitan MLX ni Apple Silicon.
