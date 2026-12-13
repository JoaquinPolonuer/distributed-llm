# Gateway de IA de la oficina

Convierte el pipeline de Macs en un servicio. Las apps de la empresa le hablan
con la API de OpenAI y una clave por equipo; cada empleado tiene su propia clave,
que su Mac recibe sola. Nadie escribe prompts en una terminal. Si una Mac se va en
medio de una respuesta, la respuesta sigue. Un panel muestra quién consumió cuánto
y qué Macs están conectadas.

```
apps (SDK de OpenAI, Open WebUI, herramientas internas)
      │ Bearer <clave del equipo>
      ▼
gateway (en la coordinadora) ── cola por prioridad ── sesión (tokens confirmados)
      │                                                  │
      │  membresía · reparto de capas · failover  ◄──────┘
      ▼
elastic.worker en cada Mac (SSH)        agente en cada Mac (heartbeats)
```

## Probarlo sin Macs

```bash
python3 -m gateway init                        # crea .cluster/gateway.json, clave admin y token de unión
python3 -m gateway keys add ventas --priority 0 # imprime la clave del equipo una sola vez
python3 -m gateway serve --simulate --show-text  # Macs simuladas, sin MLX; --show-text muestra el texto en el tablero
python3 -m dashboard --events .cluster/live.jsonl   # el tablero, en otra terminal
```

Con cualquier cliente de OpenAI:

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="sk-office-…")
for chunk in client.chat.completions.create(model="auto", stream=True,
        messages=[{"role": "user", "content": "¿Cuánto vendimos en noviembre?"}]):
    print(chunk.choices[0].delta.content or "", end="")
```

Para simular que una Mac se va a mitad de la respuesta:

```bash
curl -s localhost:8000/api/admin/simulate -H "Authorization: Bearer <clave admin>" -d '{"unplug": "martin"}'
```

El tablero muestra el aviso de failover, la Mac caída y el nuevo reparto. La respuesta
sigue en el mismo stream. La respuesta final trae `office.failovers` con el token donde
pasó y cuánto duró la pausa.

## En las Macs

En la coordinadora, editá `.cluster/gateway.json`: el host SSH de cada Mac y cuánta memoria
presta (`memory_gb`). Después:

```bash
uv run --frozen python -m gateway serve --model qwen72 --host 0.0.0.0
# con drafter dedicado y un modelo de respaldo del mismo tokenizador:
uv run --frozen python -m gateway serve --model qwen72 --draft .cluster/models/Qwen2.5-1.5B-Instruct-4bit \
    --fallback mlx-community/Qwen2.5-14B-Instruct-4bit --host 0.0.0.0
```

Prueba real de failover en una sola Mac con un modelo chico (mata una etapa a mitad de la
respuesta y compara los tokens con el modelo completo retomando desde los mismos tokens; retomar
re-lee el prefijo de una vez y eso puede cambiar un empate casi exacto, también en mlx_lm solo):

```bash
uv run --frozen python -m gateway.smoke
```

## Pasar la demo al gateway

El piloto de la hackatón corre el reparto A: la M2 Pro coordina y procesa las capas 0–20,
la M4 Pro de Chiara 21–53, la M4 Pro de Martín 54–79 y la M5 propone con el 1.5B. Para
servirlo con este gateway (API, panel, tablero, failover y auditoría en un solo proceso),
en la coordinadora:

1. Un checkout de `main` (no hace falta tocar la copia de trabajo: `git worktree add`).
   Copiá ahí `.cluster/hosts` y `.cluster/metal-compat` de la copia actual: el deploy lee
   `.cluster/metal-compat` para la M5.
2. `python -m gateway init` y, en `.cluster/gateway.json`, estos nodos. Las memorias
   reproducen exactamente el reparto A con el planificador (verificado); los hosts son los
   de `.cluster/hosts`:

```json
"coordinator": {"id": "coordinator", "label": "M2 Pro de Joaquín", "memory_gb": 13},
"nodes": [
  {"id": "chiara", "host": "<host de la M4 Pro de Chiara>", "label": "M4 Pro de Chiara", "memory_gb": 18.5},
  {"id": "martin", "host": "<host de la M4 Pro de Martín>", "label": "M4 Pro de Martín", "memory_gb": 14.5},
  {"id": "m5", "host": "<host de la M5>", "label": "M5", "memory_gb": 4}
]
```

3. Una clave para quien use la demo (el chat del QR la manda como `Authorization: Bearer`):
   `python -m gateway keys add demo --priority 0 --max-tokens 48`. El gateway responde de a
   un pedido por vez: `--max-tokens` acota cada respuesta del equipo, para que nadie ocupe
   la cola un minuto entero. La prioridad solo decide quién arranca después.
4. Servir, con el puerto que ya usan los clientes si el piloto está apagado:

```bash
uv run --frozen python -m gateway serve --model qwen72 \
    --draft "$(uv run --frozen python -c "from elastic.checkpoint import resolve; print(resolve('mlx-community/Qwen2.5-1.5B-Instruct-4bit'))")" \
    --fallback mlx-community/Qwen2.5-14B-Instruct-4bit --host 0.0.0.0 --port 8787
uv run --frozen python -m dashboard --events .cluster/live.jsonl --host 0.0.0.0   # proyector, puerto 8765
```

   El panel de administración queda en `http://<coordinadora>:8787/admin`.

Si el piloto ya tiene el 72B cargado (`elastic.ab.target_pipeline` y `draft_pipeline`),
`gateway.resident.ResidentFactory` se lo pasa al `Runner` sin cargar nada otra vez: el
runner sigue vigilando cada paso, marca la Mac que se cae, re-planifica y retoma desde los
tokens confirmados. Va primera en la cadena, antes del `--fallback`. Sirve solo el reparto
que está en memoria y nunca descarga ni arranca procesos: si muere una etapa cargada, la
respuesta sigue con el modelo de respaldo. `run_on` corre el `decode` en el hilo de MLX del
piloto. Los eventos van a `.cluster/live.jsonl` si el `Runner` recibe la `Console`.

Qué cambia frente al piloto:

- Los clientes hablan la API de OpenAI en `/v1/chat/completions` con una clave; el
  endpoint `/api/state` del piloto no existe acá (el tablero lee `.cluster/live.jsonl`).
- Con cuatro Macs el 72B ocupa tres y la M5 solo propone. Si se cae una de las tres, el
  72B ya no entra en lo que queda: la respuesta sigue con el modelo de `--fallback` desde
  el token donde se cortó (queda en `office.models` del último chunk). Para que el 72B
  sobreviva a perder la Mac de Martín, la M5 tendría que prestar unos 15 GB.
- El chat del QR, los alias, el ranking y la vista `/oficina` son del piloto: no están en
  este paquete.
- `gateway.py` en la raíz del repo y el paquete `gateway/` chocan en `python -m gateway` e
  `import gateway`: si los dos quedan en `main`, hay que renombrar el script.

### Caché de la plantilla en un piloto residente

En `python -m gateway serve` se habilita automáticamente. Si el piloto crea
su propio `ResidentFactory`, pasale `public_prefix=public_chat_prefix(tokenizer.encode_chat)`
con el mismo codificador que emplea el servicio. `Gateway.start()` prepara la
cabecera en el hilo de MLX antes de admitir pedidos. El tiempo límite es el
del primer paso. Un fallo descarta el motor para evitar leer datos parciales.

Si el piloto llama a `decode` directamente, en el hilo que ejecuta MLX y una
sola vez por cada `Pipeline` del modelo principal, usá

```python
from elastic.prefix import public_chat_prefix

target.set_public_prefix(public_chat_prefix(tokenizer.encode_chat))
target.prime_public_prefix()
```

El ejemplo usa el adaptador `MlxTokenizer`. Si usás el tokenizador MLX-LM
directamente, pasá una función que reciba la lista de mensajes y devuelva
los IDs con la misma configuración de `apply_chat_template` que el servicio.
Conservá el prompt completo al llamar a `decode`. Las etapas deben usar
`blocks` y atender un pedido por vez. Al reemplazar los pesos o modificar
la caché por fuera del pipeline, ejecutá `target.invalidate_prefix()`.
Para desactivar la reutilización en el piloto, usá `target.set_public_prefix(())`.

## Panel de administración

Con el gateway corriendo, abrí `http://<coordinadora>.local:8000/admin` y pegá la clave de
administración que imprimió `python -m gateway init`. La clave queda solo en esa pestaña
(sessionStorage). El panel se actualiza cada 5 segundos y muestra:

- **Personas y Macs**: cada persona con su equipo, su Mac y el estado de la Mac (prestando,
  libre, dueño trabajando, sin señal, desconectada), cuándo se la vio, cuánta memoria
  presta, su rol (qué capas tiene, drafter o en espera), por qué (la política del dueño),
  los tokens de hoy y el estado de su clave (activa, pendiente, clave en camino, revocada).
  Arriba aparece un aviso cuando alguien espera aprobación.
- **Consumo**: tokens, pedidos, fallidos y failovers por persona y por equipo, para hoy,
  7 o 30 días, con el cupo diario de cada equipo, los tok/s y la espera en la cola (promedio
  y máxima). Si los tok/s están bien pero la espera crece, el problema es la cola, no la red.
- **Aporte de cada Mac**: tokens que ayudó a producir y horas conectada y prestando.
- **Actividad**: las últimas respuestas (quién, equipo, tokens, estado; nunca el texto),
  el reparto actual, los failovers y si la cadena de auditoría está íntegra.
- **Acciones**: aprobar a alguien nuevo (su Mac recibe su clave en el próximo heartbeat),
  revocar una clave (deja de andar al instante), reemitirla (la vieja deja de andar y la
  Mac recibe una nueva), reactivar a alguien revocado y reactivar una Mac caída. Reemitir
  nunca reactiva: reactivar es una acción aparte. Cada acción queda en la auditoría.

El consumo y el tiempo de cada Mac se guardan en `.cluster/office.db` (SQLite, permisos
600), así que el historial y el cupo del día sobreviven a un reinicio. Los días son días
locales: el cupo se renueva a la medianoche de la oficina.

Personas sin agente (un servidor, un script, alguien con otra computadora):

```bash
python3 -m gateway people add "Martín Gómez" --team ventas   # imprime su clave una sola vez
python3 -m gateway people list
python3 -m gateway people approve <id>                        # aprobar un alta pendiente (como en el panel)
python3 -m gateway people revoke <id>
python3 -m gateway people key <id>                            # clave nueva; la anterior deja de andar
```

Los límites (pedidos por minuto, tokens por día, modelos) son del equipo y valen para todos
sus integrantes juntos. Como todas las Macs entran en `employee_team`, con los valores por
defecto toda la oficina comparte 60 pedidos por minuto y 500k tokens por día: subilos en
`.cluster/teams.json` según el tamaño de la oficina, o repartí a la gente en equipos con
`people add --team`. Un equipo no necesita clave propia: `keys add` le da una para servicios.

## Cada empleado conectado

En la Mac de cada empleado (no hace falta clonar nada):

```bash
curl -fsSL http://<coordinadora>.local:8000/install.sh | sh -s -- --join <token de unión> --owner "Ana Torres"
```

Sin `--owner` usa el nombre completo del usuario de macOS. El agente crea un secreto propio
de esa Mac y el primer heartbeat registra a la persona, atada a ese secreto, en el equipo
`employee_team` de `.cluster/gateway.json` (por defecto `oficina`), como **pendiente**. La
Mac ya presta cómputo; para usar la IA, un admin aprueba a la persona una vez en el panel y
el próximo heartbeat le entrega su clave personal, que el agente guarda en
`~/.office-ai/config.json` (permisos 600). Con `"approve_new_people": false` la clave llega
en el primer heartbeat, sin aprobación. Desde ese momento, cada vez que la Mac se enciende:

- la Mac se suma al pool y presta lo que la política del dueño permite, y
- su dueño tiene IA en `http://127.0.0.1:8642/v1`. Cualquier programa compatible con
  OpenAI (un editor, un script, una app de chat) apunta su `base_url` ahí, con cualquier
  clave: el agente agrega la clave personal y el consumo queda a nombre de esa persona.

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8642/v1", api_key="no-hace-falta")
```

Las claves solo viajan a la Mac que prueba el secreto con el que se registró: el token de
unión solo no alcanza para conseguir ni robar una. Si el agente pierde la clave (no la pudo
guardar, o se borró), lo avisa y recibe otra sola. Reinstalar el agente conserva la clave y
el secreto. Si se pierde todo `~/.office-ai` (otra Mac, borrado de cero), es una Mac nueva:
otra alta pendiente que el admin aprueba, y conviene revocar la vieja.

Instala un LaunchAgent: cada vez que la Mac se enciende y su dueño inicia sesión, el agente
manda heartbeats con memoria libre, energía, temperatura y tiempo sin uso. La política es
primero el dueño: presta casi toda la memoria solo si nadie la usa hace 5 minutos y está
enchufada; si el dueño la está usando ofrece solo memoria libre para el drafter y devuelve
sus capas (el gateway las mueve al terminar la respuesta en curso, o enseguida si no hay
ninguna); con batería, calor o carga alta no presta nada, y espera 30 s estables antes de
volver. Una Mac cuya etapa falló queda afuera 60 s aunque siga mandando heartbeats.
Para una flota, IT distribuye lo mismo como LaunchDaemon por MDM.

La Mac nueva tiene que aceptar SSH desde la coordinadora (Compartir > Sesión remota y la
clave pública de la coordinadora en `~/.ssh/authorized_keys`); el instalador no lo configura.

## Cómo sobrevive una respuesta

1. La sesión guarda los tokens que el 72B ya verificó. Es el único estado que importa.
2. Un watchdog espera cada paso. Si una etapa no responde a tiempo (Wi-Fi apagado, tapa
   cerrada) mata los procesos, en vez de esperar los 45 s del keepalive de SSH.
3. El runner averigua qué Mac se fue y la marca como caída. Si el corte lo detectó el
   watchdog, todos los procesos terminaron, así que pregunta a cada Mac con `ssh true` y
   solo culpa a la que no responde. Un error que no es de red (un bug) no reintenta.
4. El reparto se repara: las demás Macs conservan sus capas, la Mac de reserva o el drafter
   toma el tramo perdido, y si le faltan unas capas las absorbe la etapa anterior. Solo
   cargan pesos las Macs cuyo tramo cambió.
5. Si el 72B ya no entra, pasa al modelo de respaldo, que comparte tokenizador.
6. Se reconstruyen las cachés con `prompt + tokens confirmados` y se sigue. El cliente ve
   una pausa y comentarios SSE `: recovering`, nunca un error.

## Seguridad

- Claves por equipo y por persona, guardadas solo como SHA-256. Los límites por minuto y
  por día son del equipo; el cupo diario se lee del registro de uso, no de la memoria.
- El panel exige la clave admin en cada pedido, no muestra texto de prompts ni respuestas
  y se sirve con una política de contenido que solo carga sus propios archivos.
- El endpoint local del empleado escucha solo en 127.0.0.1 y rechaza pedidos que vienen
  de páginas web (con cabecera `Origin`, con un `Host` que no es 127.0.0.1 o localhost,
  como hace un ataque de DNS rebinding) o que no son JSON: una página no puede gastar el
  cupo de su dueño ni leer el endpoint. Otro usuario de la misma Mac sí podría usarlo.
- Registro de auditoría encadenado por hash (`python -m gateway audit` lo verifica). Guarda
  quién, qué equipo, cuántos tokens, qué Macs y los failovers. Nunca el texto.
- Los enlaces entre Macs ya van cifrados y autenticados por SSH.
- El token de unión y la clave admin también se guardan como hash.
- El host que manda un agente se valida como `usuario@host` antes de llegar a SSH.
- El tablero no ve prompts ni respuestas salvo con `--show-text` (puntos en su lugar), y
  `.cluster/live.jsonl` y `.cluster/audit.jsonl` se crean con permisos 600.
- La API, el instalador y los heartbeats van por HTTP sin cifrar. En una red de oficina
  real hay que ponerle TLS adelante (un proxy como Caddy con certificado interno) y servir
  el instalador por HTTPS: `curl | sh` por HTTP le deja a cualquiera en el medio correr
  código en la Mac nueva.

## Límites conocidos

- Una respuesta a la vez. Los pedidos esperan en una cola por prioridad y por turnos entre
  equipos. Atender varias a la vez (micro-batching en el pipeline) es el próximo paso.
- La coordinadora es un punto único de falla: tiene la etapa 0 y el gateway.
- Para que el failover sea rápido, la Mac de reserva tiene que tener en disco las capas que
  puede recibir. Si el reparto cambia de tamaños (otra Mac absorbe capas, o un re-plan
  completo) se cortan y copian shards nuevos, y eso tarda minutos con un 72B. Para una
  demo, hacé el failover una vez antes.
- Solo decodificación greedy: `temperature` se acepta y se ignora.
- Quien tiene el token de unión puede sumar una Mac al pool y anotarse como pendiente (hasta
  50 altas pendientes a la vez), pero no recibe una clave sin que un admin lo apruebe.
  Tratalo como un secreto de la oficina: si se filtra, `python -m gateway init --force`
  genera otro (y otra clave admin; revisá después las Macs del config). Cada alta queda en
  la auditoría como `person_registered`. Con `"issue_keys": false` en `.cluster/gateway.json`
  las claves se dan solo a mano con `people add`.
- El secreto de cada Mac se confía la primera vez que se la ve: si alguien con el token de
  unión se anota antes con el id de una Mac que todavía no se registró, esa Mac queda sin
  clave. El admin lo ve como un alta pendiente con un nombre que no corresponde.
- Los failovers recientes del panel son los desde que arrancó el gateway; el historial de
  cuántos hubo por persona sí persiste.
