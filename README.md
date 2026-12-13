# Inferencia distribuida en Macs con MLX

Una Mac coordina la generación y también ejecuta la primera parte del modelo.
Cada Mac adicional ejecuta un tramo consecutivo de capas. La lista de máquinas
se define antes de cada ejecución. Se procesa una consulta por vez, con selección
greedy y [especulación opcional para Qwen2.5](#decodificación-especulativa-con-qwen25).

## Gateway para la oficina

`python -m gateway` expone el clúster como una API compatible con OpenAI, con
claves por equipo, cola justa, auditoría y failover: si una Mac se va a mitad
de una respuesta, el gateway rearma el reparto y la respuesta sigue igual.
Cada Mac se suma sola con el agente de `nodeagent/` (LaunchAgent), y su dueño
recibe una clave personal (cuando un admin lo aprueba) y su IA en
`http://127.0.0.1:8642/v1`. Los administradores ven personas, consumo y Macs en `/admin`. Para probarlo sin Macs:
`python -m gateway serve --simulate`. Detalles en [gateway/README.md](gateway/README.md).

### Acelerar el primer token en Qwen

El gateway MLX y `elastic.live` preparan la cabecera pública del chat una vez al
arrancar. Para cada consulta, si coinciden todos los IDs de esa cabecera, las
etapas conservan esa parte de la caché KV y procesan solamente el resto de
la entrada. Se usa la plantilla del tokenizador con mensajes sintéticos para
identificar los IDs públicos. Nunca se amplía el prefijo con texto recibido.
El modelo pequeño sigue recibiendo la entrada completa.

Con la plantilla predeterminada de Qwen2.5, la suma de la prueba pasa de
73 a 49 tokens por procesar. En cuatro etapas con activaciones de 16 KiB por
token, se evitan unos 1,88 MiB de transferencias por acierto. Si cambia la
cabecera o se reconstruye el reparto, se procesa una entrada completa.
El parámetro `--no-prefix-cache` desactiva la preparación y la reutilización
en ambos comandos. Los benchmarks anteriores mantienen el procesamiento completo.

El evento `step` de fase `prefill` informa `reused_prefix_tokens`, `prefill_tokens`
y el tiempo `verify_s`. Con trazas, `activity` separa el cálculo y las esperas
por etapa. El tiempo para preparar la cabecera al arrancar está fuera de la
medición por consulta. El tamaño de los bloques puede afectar al redondeo en
modelos cuantizados. Para comparar los IDs y las medianas del primer token con
un modelo local pequeño ya descargado, ejecutá

```bash
uv run --frozen python -m elastic.bench_prefix \
  --model .cluster/models/Qwen2.5-0.5B-Instruct-4bit --repeats 8 --tokens 48
```

Si integrás un piloto que ya tiene el modelo cargado, ver el
[ejemplo para el proceso residente](gateway/README.md#caché-de-la-plantilla-en-un-piloto-residente).

## Uso en la coordinadora

Se necesita Apple Silicon, Metal, `uv`, `ssh` y `rsync`. La primera ejecución
requiere Internet para instalar las dependencias y descargar
[Qwen3-0.6B de 4 bits](https://huggingface.co/mlx-community/Qwen3-0.6B-4bit)
con una revisión fija si se usa el modelo por defecto. Para usar directamente
el 72B ya repartido, corré `./run "Hola" --model qwen72` o `elastic.ab`.
El entorno usa Python 3.12 y las versiones de `uv.lock`.

```bash
./run "¿Cuál es la capital de Argentina? Respondé en una oración."
./run "Contá del uno al cinco." --max-tokens 32 --verify
```

`./run` agrega una etapa por línea de `.cluster/hosts`, además de la
coordinadora. Si el archivo no existe o está vacío, se ejecuta todo localmente.
La lista es privada y se excluye de Git. Se puede cambiar entre ejecuciones.
Los rangos de capas que imprime el programa incluyen ambos extremos.

## Modelos grandes en cuatro Macs

Los alias `qwen72` y `gemma31` fijan el modelo, la revisión y el reparto.
Las cuatro Macs necesitan Internet para descargar directamente los rangos de
bytes de sus propias capas. La coordinadora descarga también el tokenizador,
la configuración y los índices en `.cluster/models/`. No necesita guardar una
copia completa de ninguno de estos dos modelos.

| Alias | Modelo denso | Capas en orden | Pesos por Mac (GiB) |
|---|---|---|---|
| `qwen72` | [Qwen2.5-72B-Instruct, 4 bits](https://huggingface.co/mlx-community/Qwen2.5-72B-Instruct-4bit) | 13, 18, 30, 19 | 7,28 / 8,28 / 13,79 / 8,74 |
| `gemma31` | [Gemma 4-31B-IT, 8 bits](https://huggingface.co/mlx-community/gemma-4-31b-it-8bit) | 12, 17, 24, 7 | 7,19 / 8,17 / 11,59 / 3,43 |

Se toma primero la coordinadora y después el orden de `.cluster/hosts`.
El reparto presupone 16, 16, 24 y 24 GB de RAM y reserva más disco en
la última Mac. Gemma usa solo texto, con atención global y de ventana
deslizante. `./run` usa generación greedy en ambos modelos.

```bash
# Descargar o reanudar las partes en paralelo entre las Macs
uv run --frozen python -m elastic.fetch qwen72 gemma31

# Volver a usar las partes descargadas
./run "¿Cuánto es 16 + 16 + 24 + 24?" --model qwen72
./run "¿Cuánto es 16 + 16 + 24 + 24?" --model gemma31

# Comparación corta con dos prompts iguales en ambos modelos
./compare
```

Una parte incompleta queda como `weights.part`. Al reanudar se comprueban la
cabecera, los rangos HTTP y el tamaño esperado. Esta ruta no valida la suma
SHA-256 del archivo original completo. El modo `--verify` requiere una copia
local completa y se desactiva para estos alias. Cambiar el orden de las Macs
o las cantidades con `--layers` puede requerir espacio para otras partes.

## Decodificación especulativa con Qwen2.5

`elastic.ab` compara dos repartos del 72B Instruct a 4 bits. Cada prueba
usa **un único drafter** Qwen2.5 Instruct a 4 bits, de 0.5B o 1.5B.
El orden es la coordinadora y luego las tres líneas de `.cluster/hosts`.

| Prueba | Capas del 72B por Mac | Capas del 0.5B | Capas del 1.5B |
|---|---|---|---|
| A, drafter dedicado | 21 / 0 / 33 / 26 | 0 / 24 / 0 / 0 | 0 / 28 / 0 / 0 |
| B, drafter repartido | 13 / 18 / 30 / 19 | 6 / 6 / 6 / 6 | 7 / 7 / 7 / 7 |

A reutiliza las partes de B y agrega 8 capas en la coordinadora (3,68 GiB)
y 10 en la tercera Mac (4,60 GiB). Las últimas 7 capas de esa tercera
etapa se ejecutan en la cuarta Mac (3,22 GiB). Con `--ram-tail`, si
esas 7 capas faltan en disco se descargan directamente a RAM en cada
arranque de A y se liberan al cerrar el proceso.
En A se intercambian IDs una vez por tanda con la segunda Mac. En B
cada token propuesto atraviesa las etapas del drafter vía la coordinadora.
En ambos casos el 72B verifica la tanda en una pasada, acepta el prefijo
coincidente y elige el siguiente token. Se recortan las cachés KV al
último prefijo confirmado antes de continuar.

```bash
uv run --frozen python -u -m elastic.ab --modes A B --drafts 0.5 1.5 --k 2 4 --max-tokens 48
uv run --frozen python -m elastic.ab_report .cluster/ab.jsonl
```

Cada reparto arranca con un control greedy sin drafter. Se calienta cada
configuración, se prueban una suma y una función Python y se comparan los
IDs completos con el control de cada reparto y con el primero de la corrida.
El comando sale con error si hay diferencias. Se pueden elegir un solo
reparto, tamaño o K, pasar otro texto con `--prompt` o usar `--repeats 3`.
K es el máximo de tokens propuestos por tanda. Los rangos del JSONL
excluyen el extremo superior.

Cada ejecución agrega filas a `.cluster/ab.jsonl`. Usá `--output` para
separar corridas. El archivo contiene los IDs de salida, tiempos y
aceptación por tanda. `total_s` incluye procesar el prompt en ambos
modelos y excluye la carga y el calentamiento. `tps` usa los tokens
posteriores al primero divididos por `decode_s`. Los tiempos de transporte
forman parte de `draft_s` y `verify_s`. Incluyen copias, serialización,
SSH y espera de procesos. El drafter y la verificación se ejecutan en serie.

`elastic.ab_report` también acepta varios archivos. Verifica la igualdad
de los tokens por prompt entre sesiones y pide el mismo conjunto de
consultas en cada configuración. Calcula la velocidad dividiendo el total
de tokens posteriores al primero por el tiempo acumulado de generación.
El factor compara cada resultado con el control de su propio reparto.

## Adelantar la próxima tanda en la Mac dedicada

`elastic.ssd` usa el reparto A con el 72B y el 1.5B. Implementa la idea de
[Speculative Speculative Decoding](https://arxiv.org/abs/2603.03251)
en su versión greedy más sencilla, con una sola ronda de anticipación.

1. El 1.5B propone hasta cuatro tokens. El 72B los verifica.
2. Mientras espera, el 1.5B puede preparar la continuación si se aceptan
   todos (`one`), o también si se aceptan 0, 1, 2 o 3 (`branches`).
   En `serial` espera sin adelantar nada.
3. Si la propuesta era `A B C D` y se aceptan dos, el 72B agrega una
   corrección `X`. Solo sirve una rama preparada para `A B X`. Se adivina
   `X` eligiendo la alternativa más probable a `C` según el 1.5B. Si se
   aceptan todos, también hay que acertar el token extra que agrega el 72B.
4. Si hay coincidencia exacta, la siguiente tanda ya tiene candidatos.
   Si falla, el 1.5B los genera desde el prefijo confirmado. El 72B
   siempre verifica los candidatos antes de emitirlos.

El 1.5B recorre las ramas de mayor a menor prefijo reutilizando una sola
caché KV. Devuelve todas juntas. Si la verificación termina antes, la
coordinadora espera esa respuesta. `ready_hits` cuenta aciertos que ya
estaban disponibles al terminar la verificación y `hits` los usados,
incluyendo los tardíos.

```bash
uv run --frozen python -u -m elastic.ssd --k 4 --repeats 3 --output .cluster/prueba.jsonl
uv run --frozen python -m elastic.ssd_report .cluster/prueba.jsonl
```

Usá un archivo nuevo por corrida. Se rota el orden en cada repetición y
se comparan los tokens de salida con el 72B sin drafter. En `events` cada
intervalo guarda etapa, actividad, comienzo y fin en segundos de generación.
Las etapas 0, 1 y 2 corresponden al 72B en orden de ejecución y la 3 al
drafter. Los procesos remotos miden el tiempo de cálculo. Para ubicarlo
en la línea de tiempo se reparte el resto de la ida y vuelta a partes
iguales antes y después. Ese resto incluye SSH, copias y espera del proceso.
La inactividad indica tiempo sin trabajo ni intercambio registrado para esa
consulta. Una Mac puede estar ejecutando otras tareas en ese intervalo.

### Anticipación adaptativa

Con `--mode adaptive` el drafter entrega cada rama apenas termina de calcularla.
Empieza por el prefijo más largo e intenta hasta cinco ramas. Después de la
primera, estima si entra otra dentro del 80% de la media móvil del tiempo de
verificación. Si el 72B termina primero y el drafter sigue ocupado, puede
seguir generando por su cuenta. Solo reutiliza una continuación si llegó a
tiempo y coincide exactamente con lo confirmado. Antes de cerrar la consulta
se termina de leer cualquier respuesta pendiente.

Para comparar en las cuatro Macs, usá un archivo nuevo y elegí los modos.
Sin `--mode`, `elastic.ssd` sigue comparando `serial`, `one` y `branches`.

```bash
uv run --frozen python -u -m elastic.ssd --mode serial branches adaptive --k 4 --repeats 3 --output .cluster/adaptive.jsonl
uv run --frozen python -m elastic.ssd_report .cluster/adaptive.jsonl
```

Para usarlo en el [tablero en vivo](dashboard/README.md), ejecutá
`uv run --frozen python -u -m elastic.live --mode adaptive` en la coordinadora.
El modo predeterminado de `elastic.live` sigue siendo `branches`.

El modo adaptativo conserva las capas originales de ambos modelos. La búsqueda
de recorridos alternativos solo se activa en el [experimento local](benchmarks/mezcla-local.md).
Los [resultados locales](BENCHMARK.md#anticipación-adaptativa-en-una-mac)
se midieron con el 1.5B y el 0.5B. Queda medir el 72B en cuatro Macs.

## Sumar otra Mac

1. Conectá las Macs a la misma red y mantenelas despiertas. En la otra Mac,
   activá [Remote Login](https://support.apple.com/guide/mac-help/allow-a-remote-computer-to-access-your-mac-mchlp1066/mac)
   en **System Settings → General → Sharing**. Habilitá solo el usuario elegido.
   Con eso alcanza. Dejá apagados Remote Management y el acceso completo al disco.
2. En la coordinadora, usá la clave dedicada del proyecto. Si todavía no existe,
   creala una sola vez con `ssh-keygen -t ed25519 -f ~/.ssh/id_ed25519_distributed_llm -C distributed-llm`.
   Para claves con contraseña, cargalas en tu agente SSH antes de ejecutar el programa.
3. Desde la coordinadora, reemplazá el destino en este bloque. Verificá la huella de la
   Mac al conectarte por primera vez. Ingresá la contraseña de ese usuario solo
   en el pedido interactivo de SSH. La clave pública permite ejecutar comandos
   con los permisos del usuario remoto. La opción `restrict` desactiva la
   terminal interactiva y el reenvío de puertos y de agente.

```bash
host=usuario@otra-mac.local
key="$HOME/.ssh/id_ed25519_distributed_llm"
printf '\nrestrict %s\n' "$(cat "$key.pub")" | ssh -T "$host" \
  'umask 077 && mkdir -p ~/.ssh && chmod 700 ~/.ssh && cat >> ~/.ssh/authorized_keys && chmod 600 ~/.ssh/authorized_keys'
ssh -T -o BatchMode=yes -o IdentitiesOnly=yes -i "$key" "$host" 'uname -sm'
```

4. Cuando devuelva `Darwin arm64`, agregá esa Mac una sola vez.

```bash
mkdir -p .cluster
printf '%s\n' "$host" >> .cluster/hosts
./run "Decí hola." --verify
```

La primera vez se copia el ejecutable de uv desde la coordinadora y se instala
el entorno del proyecto en `~/distributed-llm` en cada Mac remota. En las
Macs migradas, `~/.distributed-llm` es un enlace al mismo directorio para
mantener las rutas del entorno. uv también
puede guardar Python y paquetes en su caché de usuario. Las Macs remotas
necesitan Internet para esa instalación inicial. El programa usa las claves
de host ya conocidas por SSH y falla si no puede conectarse a una Mac de la lista.

Si una M5 falla al compilar un kernel `affine_qmm_t_nax` con el error
`unsupported deferred-static-alloca-size`, agregá su destino SSH a
`.cluster/metal-compat` en la coordinadora, una línea por destino, exactamente
como aparece en `.cluster/hosts`. Esto selecciona `MLX_METAL_GPU_ARCH=applegpu_g16g`
solo para ese proceso remoto. Sigue usando la GPU sin los kernels NAX.
Para probar de nuevo la ruta nativa, quitá esa línea y corré con `--verify`.

Para quitar una Mac del reparto, sacá su línea de `.cluster/hosts`. Para revocar
la autorización, eliminá la línea de esa clave pública de
`~/.ssh/authorized_keys` en esa Mac. Si ya no usás SSH, podés apagar Remote Login.

## Modelo y reparto

También se admiten directorios locales y repositorios de Qwen3 denso para MLX
con atención completa. Para un repositorio se puede fijar el commit con
`--revision`. La ruta local debe contener configuración, tokenizador y pesos
`model*.safetensors`.

```bash
./run "Explicá la fotosíntesis." --model ~/Models/mlx/Qwen3-4B-4bit
# Ejemplo para el modelo predeterminado de 28 capas y dos Macs
./run "Hola" --layers 10,18
```

El reparto automático iguala la cantidad de capas, con una diferencia máxima
de una capa. La coordinadora también guarda los embeddings, la normalización
final y la proyección de salida, por lo que puede usar más memoria. Con
`--layers` se indica la cantidad de capas de cada Mac en orden, empezando
por la coordinadora. El programa no estima la RAM libre. Reservá margen
para macOS, las activaciones y la caché KV de cada etapa.

Para la ruta tradicional de checkpoint local o ID de Hugging Face, la
coordinadora conserva el checkpoint completo en disco. Lee los tensores
por bloques y guarda una copia repartida en `.cluster/<id>/` por cada modelo
y distribución. Cada Mac remota recibe solo los pesos que le corresponden y los
conserva en `~/distributed-llm/stages/`. Las transferencias interrumpidas
pueden continuar desde el archivo `.part`. La Mac remota compara el SHA-256
con el de la coordinadora antes de publicar los pesos. Los repartos anteriores permanecen
en caché. Para liberar espacio, con los procesos detenidos se pueden borrar
los subdirectorios de repartos viejos. Conservá `.cluster/hosts`.

### Qwen3-32B a 3 bits en cuatro Macs

Para el checkpoint local de 64 capas, con 16 GB en la coordinadora y
16, 24 y 24 GB en las otras Macs en el orden de `.cluster/hosts`, ejecutá

```bash
./run "¿Por qué el cielo es azul? Respondé en una oración." \
  --model "$HOME/Models/mlx/Qwen3-32B-3bit" --layers 11,13,20,20 --max-tokens 96
```

| Mac | Capas | Pesos en GiB |
|---|---|---:|
| Coordinadora | 0–10 | 2,82 |
| Segunda | 11–23 | 2,58 |
| Tercera | 24–43 | 3,97 |
| Cuarta | 44–63 | 3,97 |

Los pesos suman 13,35 GiB. La primera ejecución crea las partes en disco
y transfiere unos 10,53 GiB por la red local. Conservá el argumento
`--layers` para reutilizar las partes. Si lo omitís se crea otro reparto,
con 16 capas por Mac. Evitá `--verify` en la coordinadora de 16 GB porque
intenta cargar los 13,35 GiB completos además de la memoria de trabajo.

Cada proceso carga su parte en MLX y mantiene la caché KV de sus capas.
Las activaciones viajan en binario por sesiones SSH persistentes durante
la consulta, pasando por la coordinadora entre etapas. La última etapa devuelve
el último vector oculto a la coordinadora para elegir el próximo token. Al
terminar se cierran los procesos remotos y se descarta el contexto.

## Verificación

`--verify` compara los IDs generados con el modelo completo de MLX-LM,
incluido el token de fin si se emitió. **Usalo solo cuando el modelo completo
quepa en la memoria de la coordinadora.**

Cada proceso pide a Metal mantener los pesos de su etapa en memoria durante
la consulta, hasta el tamaño de trabajo recomendado por el dispositivo.
El límite anterior se restaura al salir.

La CLI mide la sincronización y carga de las etapas por separado. El tiempo
al primer token empieza cuando las etapas están listas e incluye procesar el
prompt. La tasa de generación cuenta los tokens posteriores al primero hasta
el último, incluido el de fin si se emitió. Para medir todo desde el arranque,
incluida la preparación de las partes, anteponé `/usr/bin/time -p` al comando
y leé el valor de `real`.

### Medir red y cómputo

Una vez instalados los entornos, corré los comandos en serie y con las
descargas detenidas para evitar que compitan con la medición.

```bash
uv run --frozen python -m elastic.network
./compare
```

La prueba de red usa las sesiones SSH de la LAN. Mide 40 viajes de ida y
vuelta por tamaño tras tres de calentamiento. Envía 1 byte, 10,5 KiB
(Gemma) y 16 KiB (Qwen2.5) por sentido. Mide además el caudal efectivo
de 16 MiB en cada dirección, sin compresión. La mediana refleja una ida
y vuelta típica. El percentil 95 permite detectar demoras ocasionales.

`./compare` agrega una línea por consulta a `.cluster/compare.jsonl`.
También se puede indicar `--metrics ruta.jsonl` en `./run`.
Cada paso distingue el procesamiento del prompt (`prefill`) de la generación
posterior al primer token (`decode`). Por etapa se informa el tiempo de
cómputo sincronizado (`compute_s`), los bytes de activaciones en ambos
sentidos (`payload_bytes`) y el tiempo restante del viaje (`transport_s`).
Este último incluye SSH, copias, conversión y espera del proceso además de
la red. La coordinadora también dedica tiempo a la proyección de salida y
a decodificar el texto, fuera del tiempo por etapa.

Para probar sin consultar la lista de Macs, invocá el módulo directamente.
Cada `--host local` agrega un proceso local. También se puede especificar
un destino SSH por cada `--host`.

```bash
uv run --frozen python -m elastic "Hola" --host local --host local --verify
uv run --frozen python -m unittest discover -v
```

Los tests crean modelos pequeños con pesos sintéticos en archivos temporales.
Cubren el reparto, el protocolo binario, pesos compartidos y separados, el
procesamiento del prompt por bloques, las posiciones de caché y el fin de generación.
