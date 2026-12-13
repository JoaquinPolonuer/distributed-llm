"""Parse and validate telemetry lines. Unknown event types are kept out, not fatal."""
import json
import math

SCHEMA = 1
REQUIRED = {
    "session": (),
    "node": ("node", "status", "role"),
    "request_start": ("request",),
    "step": ("request", "draft", "accepted", "committed"),
    "request_end": ("request", "tokens"),
    # Written by elastic.meter, a separate process. Optional: receipts fall
    # back to labelled estimates and assumptions without them.
    "power": ("node", "watts"),
    "egress": ("node", "external"),
    # Written by the office gateway (python -m gateway serve).
    "plan": ("stages",),
    "failover": ("at_token", "lost"),
    "fleet": ("node", "state"),
}
STATUSES = ("joining", "up", "down", "suspect", "draining")
ROLES = ("coordinator", "target", "drafter", "standby")


class InvalidEvent(ValueError):
    pass


def parse(line):
    """Return a validated event dict, or None for blank and unknown-type lines.

    Raises InvalidEvent for malformed lines so the caller can count them.
    """
    line = line.strip()
    if not line:
        return None
    try:
        event = json.loads(line)
    except json.JSONDecodeError as exc:
        raise InvalidEvent(f"JSON inválido: {exc}") from None
    return validate(event)


def validate(event):
    if not isinstance(event, dict):
        raise InvalidEvent("Se esperaba un objeto")
    if event.get("v") != SCHEMA:
        raise InvalidEvent(f"Versión de esquema no soportada: {event.get('v')!r}")
    if not _number(event.get("t")):
        raise InvalidEvent("Falta la marca de tiempo t")
    kind = event.get("type")
    if kind not in REQUIRED:
        return None
    missing = [f for f in REQUIRED[kind] if f not in event]
    if missing:
        raise InvalidEvent(f"{kind} sin {', '.join(missing)}")
    if kind == "node":
        if event["status"] not in STATUSES or event["role"] not in ROLES:
            raise InvalidEvent("Estado o rol de nodo inválido")
        layers = event.get("layers")
        if layers is not None and not (
                isinstance(layers, list) and len(layers) == 2
                and all(_integer(x) for x in layers) and 0 <= layers[0] < layers[1]):
            raise InvalidEvent("layers debe ser [inicio, fin) con enteros")
    if kind == "step":
        draft, committed, accepted = event["draft"], event["committed"], event["accepted"]
        if not (isinstance(draft, list) and isinstance(committed, list)
                and all(isinstance(x, str) for x in draft + committed)):
            raise InvalidEvent("draft y committed deben ser listas de texto")
        if not _integer(accepted) or not 0 <= accepted <= len(draft):
            raise InvalidEvent("accepted fuera de rango")
        if len(committed) < accepted:
            raise InvalidEvent("committed debe incluir los tokens aceptados")
        activity = event.get("activity", [])
        if not isinstance(activity, list) or not all(_interval(a) for a in activity):
            raise InvalidEvent("activity debe ser una lista de intervalos")
    if kind == "power" and not (_number(event["watts"]) and event["watts"] >= 0):
        raise InvalidEvent("watts debe ser un número no negativo")
    if kind == "egress":
        external, connections = event["external"], event.get("connections", 0)
        if not (isinstance(external, list) and all(isinstance(x, str) for x in external)):
            raise InvalidEvent("external debe ser una lista de direcciones")
        if not _integer(connections) or connections < 0:
            raise InvalidEvent("connections debe ser un entero no negativo")
    if kind == "failover":
        lost, gap = event["lost"], event.get("gap_s", 0)
        if not (isinstance(lost, list) and all(isinstance(x, str) for x in lost)):
            raise InvalidEvent("lost debe ser una lista de nodos")
        if not _integer(event["at_token"]) or event["at_token"] < 0 or not _number(gap):
            raise InvalidEvent("at_token y gap_s deben ser números")
    if kind == "plan" and not isinstance(event["stages"], list):
        raise InvalidEvent("stages debe ser una lista")
    if kind == "request_start" and not isinstance(event.get("team", ""), (str, type(None))):
        raise InvalidEvent("team debe ser texto")
    return event


def _integer(x):
    return isinstance(x, int) and not isinstance(x, bool)


def _number(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _interval(a):
    return (isinstance(a, dict) and isinstance(a.get("node"), str)
            and isinstance(a.get("kind"), str) and _number(a.get("start"))
            and _number(a.get("end")) and a["start"] <= a["end"])
