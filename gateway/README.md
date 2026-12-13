# Gateway de IA de la oficina

Convierte el pipeline de Macs en un servicio. Las apps de la empresa le hablan
con la API de OpenAI y una clave por equipo. Nadie escribe prompts en una terminal.
Si una Mac se va en medio de una respuesta, la respuesta sigue.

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

## Sumar una Mac con un comando

En la Mac nueva (no hace falta clonar nada):

```bash
curl -fsSL http://<coordinadora>.local:8000/install.sh | sh -s -- --join <token de unión>
```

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

- Claves por equipo, guardadas solo como SHA-256, con límite por minuto y tokens por día.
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
