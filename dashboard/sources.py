"""Where events come from: a live file, a recorded file, or a simulation.

Every source is an iterator of raw lines (str) so the server applies the same
parsing and validation to all of them. `clock` and `sleep` are injectable to
keep tests instant.
"""
import json
import random
import time
from pathlib import Path


def follow(path, stop, *, poll_s=0.1, sleep=time.sleep):
    """Yield complete lines from `path` as they are appended, like `tail -F`.

    Waits for the file to exist, starts from the beginning, holds back a
    partial last line until its newline arrives, and starts over if the file
    is truncated or replaced (a new run reusing the same name).
    """
    path = Path(path)
    handle, identity, pending = None, None, b""
    try:
        while not stop.is_set():
            if handle is None:
                try:
                    handle = path.open("rb")
                except FileNotFoundError:
                    sleep(poll_s)
                    continue
                identity = _identity(path)
                pending = b""
            chunk = handle.read()
            if chunk:
                pending += chunk
                *lines, pending = pending.split(b"\n")
                for line in lines:
                    yield line.decode("utf-8", errors="replace")
                continue
            current = _identity(path)
            if current is None or current[0] != identity[0] or current[1] < handle.tell():
                # Replaced or truncated: reopen and read the new run from its start.
                handle.close()
                handle = None
                continue
            sleep(poll_s)
    finally:
        if handle is not None:
            handle.close()


def _identity(path):
    try:
        st = path.stat()
    except FileNotFoundError:
        return None
    return st.st_ino, st.st_size


def replay(path, stop, *, speed=1.0, loop=False, max_gap_s=3.0, clock=time.time,
           sleep=time.sleep):
    """Re-emit a recorded run at its original pace, shifted to the present.

    This is the stage backup when the Wi-Fi fails: record a rehearsal with
    `elastic.live`, then replay that file. Pauses longer than `max_gap_s`
    (model loading, someone typing, several runs appended to one file) are
    shortened to that length so the replay keeps moving.
    """
    events = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(event, dict) and isinstance(event.get("t"), (int, float)):
            events.append(event)
    if not events:
        return
    events.sort(key=lambda e: e["t"])
    # Recorded time -> replay offset in recorded seconds, with long pauses cut.
    offsets, previous, skipped = [], events[0]["t"], 0.0
    for event in events:
        skipped += max(0.0, event["t"] - previous - max_gap_s)
        previous = event["t"]
        offsets.append(event["t"] - events[0]["t"] - skipped)
    while not stop.is_set():
        start = clock()
        for event, offset in zip(events, offsets):
            due = start + offset / speed
            while not stop.is_set() and (wait := due - clock()) > 0:
                sleep(min(wait, 0.2))
            if stop.is_set():
                return
            yield json.dumps(_shift(event, event["t"] - offset, due, speed))
        if not loop:
            return
        # Pause between loops so the screen shows the finished answer.
        sleep(3)


def _shift(event, anchor, due, speed):
    """Map recorded times to the replay clock. `anchor` (recorded) lands on `due`.

    Activity intervals keep their position relative to their own event.
    """
    out = dict(event, t=due)
    activity = event.get("activity")
    if isinstance(activity, list):
        # Malformed intervals pass through unchanged and fail validation later.
        out["activity"] = [
            dict(a, start=due + (a["start"] - event["t"]) / speed,
                 end=due + (a["end"] - event["t"]) / speed)
            if isinstance(a, dict) and all(isinstance(a.get(k), (int, float)) for k in ("start", "end"))
            else a
            for a in activity]
    return out


# A canned answer for the simulator. Words stand in for tokens and, like
# real BPE tokens, carry their leading space.
ANSWER = ("La memoria total es 80 GB porque 16 + 16 + 24 + 24 = 80 y cada Mac aporta "
          "su memoria unificada para guardar una parte del modelo de 72 mil millones "
          "de parámetros mientras la cuarta propone los próximos tokens.").split()
ANSWER = [ANSWER[0], *(" " + w for w in ANSWER[1:])]
SIM_NODES = (
    ("coordinator", "coordinator", "M2 Pro · coordinadora", [0, 21]),
    ("stage1", "target", "M4 Pro · Chiara", [21, 54]),
    ("stage2", "target", "M4 Pro · Martín", [54, 80]),
    ("drafter", "drafter", "M5 · drafter 1.5B", None),
)


SIM_TEAMS = ("Ventas", "Legal", "Producto")
# Chip watts while computing, like the measured M-series range. Labelled
# "simulado" on the receipt.
SIM_WATTS = {"coordinator": 22.0, "stage1": 31.0, "stage2": 30.0, "drafter": 18.0}


def simulate(stop, *, seed=0, k=4, acceptance=0.88, verify_s=0.4, draft_s=0.15,
             clock=time.time, sleep=time.sleep):
    """Synthetic events shaped like a real run, for rehearsing the screen.

    The screen labels this source SIMULADO. Defaults follow the measured
    1.5B drafter: each proposal survives with probability `acceptance`, which
    lands near the measured 70 % of proposed tokens accepted. Every third answer the drafter drops
    out and rejoins, to rehearse the membership view. Power samples and
    LAN-only egress checks feed the receipts, with source `simulado`.
    """
    rng = random.Random(seed)
    request = 0

    def emit(kind, **fields):
        return json.dumps(dict(v=1, t=clock(), type=kind, **fields), ensure_ascii=False)

    def pause(seconds):
        end = clock() + seconds
        while not stop.is_set() and clock() < end:
            sleep(min(0.1, end - clock()))

    for node, role, label, layers in SIM_NODES:
        yield emit("node", node=node, status="joining", role=role, label=label, layers=layers)
        pause(0.6)
    for node, role, label, layers in SIM_NODES:
        yield emit("node", node=node, status="up", role=role, label=label, layers=layers)
        pause(0.4)
    drafter_up = True
    while not stop.is_set():
        request += 1
        yield emit("request_start", request=request, prompt="¿Cuánta memoria suman las cuatro Macs?",
                   k=k if drafter_up else 0, mode="branches" if drafter_up else "serial",
                   model="qwen72 (simulado)", prompt_tokens=42,
                   team=SIM_TEAMS[(request - 1) % len(SIM_TEAMS)])
        pause(1.2)
        yield emit("step", request=request, phase="prefill", draft=[], accepted=0,
                   committed=[ANSWER[0]], activity=[])
        decode_start = clock()
        words = ANSWER[1:]
        produced = 0
        while produced < len(words) and not stop.is_set():
            if request % 3 == 0 and produced >= len(words) // 2 and drafter_up:
                drafter_up = False
                yield emit("node", node="drafter", status="down", role="drafter",
                           label=SIM_NODES[3][2])
            n = min(k, len(words) - produced) if drafter_up else 0
            truth = words[produced:produced + n + 1]
            accepted = 0
            while accepted < n and rng.random() < acceptance:
                accepted += 1
            # A rejected proposal always differs from what the 72B commits.
            wrong = [w for w in (" pero", " solo", " unos", " 64", " y") if w not in truth]
            draft = truth[:accepted] + [rng.choice(wrong) for _ in range(n - accepted)]
            committed = truth[:accepted + 1]
            t0 = clock()
            d = draft_s * (0.4 if rng.random() < 0.6 else 1) if n else 0
            v = verify_s * rng.uniform(0.85, 1.2)
            activity = []
            if n:
                activity.append(dict(node="drafter", kind="draft", start=t0, end=t0 + d))
            cursor = t0 + d
            for node in ("coordinator", "stage1", "stage2"):
                hop = v / 3
                activity.append(dict(node=node, kind="target", start=cursor,
                                     end=cursor + hop * 0.8))
                activity.append(dict(node=node, kind="io", start=cursor + hop * 0.8,
                                     end=cursor + hop))
                cursor += hop
            if n:
                activity.append(dict(node="drafter", kind="ahead", start=t0 + d,
                                     end=t0 + d + v * 0.7))
            pause(d + v)
            produced += len(committed)
            for node, _, _, _ in SIM_NODES:
                if node != "drafter" or drafter_up:
                    watts = round(SIM_WATTS[node] * rng.uniform(0.85, 1.1), 2)
                    yield emit("power", node=node, watts=watts, source="simulado")
            if produced % 8 < len(committed):  # about every 8 tokens, like a 5 s check
                for node, _, _, _ in SIM_NODES:
                    yield emit("egress", node=node, external=[], source="simulado",
                               connections=2 if node == "coordinator" else 1)
            yield emit("step", request=request, phase="decode", draft=draft, accepted=accepted,
                       committed=committed, prefetched=bool(n and rng.random() < 0.6),
                       draft_s=d, verify_s=v, activity=activity)
        decode_s = clock() - decode_start
        yield emit("request_end", request=request, tokens=1 + produced, decode_s=decode_s,
                   total_s=decode_s + 1.2,
                   tps=produced / decode_s if produced and decode_s > 0 else None)
        if not drafter_up:
            pause(1.5)
            yield emit("node", node="drafter", status="joining", role="drafter",
                       label=SIM_NODES[3][2])
            pause(2.0)
            yield emit("node", node="drafter", status="up", role="drafter",
                       label=SIM_NODES[3][2])
            drafter_up = True
        pause(2.5)
