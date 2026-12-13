"""Command line of the office gateway.

    python -m gateway init                      create .cluster/gateway.json and secrets
    python -m gateway keys add ventas --priority 0
    python -m gateway people add "Ana Pérez" --team ventas   a personal key, printed once
    python -m gateway people list | revoke <id> | key <id>
    python -m gateway serve --simulate          no Macs needed: rehearse and develop
    python -m gateway serve --model qwen72      the real cluster (run on the coordinator)
    python -m gateway serve --model <mlx folder or HF id> --local-nodes 3
    python -m gateway audit                     check the audit log's hash chain

Secrets (team keys, personal keys, the admin key, the agent join token) are
printed once and stored only as SHA-256 hashes. People, usage and Mac time
live in .cluster/office.db; the admin panel is at http://<gateway>/admin.
"""
from __future__ import annotations

import argparse
import json
import logging
import secrets
import signal
import sys
import threading
from pathlib import Path

from .audit import AuditLog, verify
from .auth import KeyStore, Limits, Team, digest, new_key, valid_team_name
from .ledger import Database
from .membership import Membership
from .people import People
from .runner import Runner, RunnerConfig
from .server import make_server
from .service import Gateway, Settings

GiB = 2**30
CLUSTER = Path(".cluster")
CONFIG = CLUSTER / "gateway.json"
KEYS = CLUSTER / "teams.json"
AUDIT = CLUSTER / "audit.jsonl"
DB = CLUSTER / "office.db"
EVENTS = CLUSTER / "live.jsonl"

# Reparto A of the README: the coordinator holds stage 0, two Macs the rest of
# the 72B and the M5 drafts. Edit .cluster/gateway.json to match your office.
EXAMPLE = {
    "employee_team": "oficina",  # team of the personal keys that agents receive
    "issue_keys": True,  # false: personal keys only by hand (people add)
    "approve_new_people": True,  # an admin approves each new Mac's owner once, in the panel
    "coordinator": {"id": "coordinator", "label": "M2 Pro de Joaquín", "memory_gb": 14},
    "nodes": [
        {"id": "chiara", "host": "chiara@chiara-mbp.local", "label": "M4 Pro de Chiara",
         "memory_gb": 20},
        {"id": "martin", "host": "martin@martin-mbp.local", "label": "M4 Pro de Martín",
         "memory_gb": 20},
        {"id": "m5", "host": "user@m5.local", "label": "M5", "memory_gb": 16},
    ],
}


def load_config(path: Path) -> dict:
    if not path.exists():
        raise SystemExit(f"Falta {path}. Corré primero: python -m gateway init")
    return json.loads(path.read_text())


def cmd_init(args) -> None:
    if args.config.exists() and not args.force:
        raise SystemExit(f"{args.config} ya existe (usá --force para reemplazarlo)")
    admin, join = "adm-" + secrets.token_urlsafe(24), "join-" + secrets.token_urlsafe(24)
    config = dict(EXAMPLE, admin_key_sha256=digest(admin), agent_token_sha256=digest(join))
    args.config.parent.mkdir(parents=True, exist_ok=True)
    args.config.write_text(json.dumps(config, indent=2, ensure_ascii=False))
    args.config.chmod(0o600)
    print(f"Creado {args.config}. Revisá los hosts y la memoria que presta cada Mac.")
    print(f"Clave de administración (se muestra una sola vez): {admin}")
    print(f"Token para unir Macs (nodeagent --join): {join}")


def cmd_keys(args) -> None:
    store = KeyStore.load(args.keys)
    if args.action == "list":
        for t in store.teams:
            print(f"{t.name}\tprioridad {t.priority}\t{t.requests_per_minute}/min\t"
                  f"{t.tokens_per_day} tokens/día\t{','.join(t.models) or 'todos'}\t"
                  f"máx. {t.max_tokens or 'sin tope'} por respuesta")
        return
    key = new_key()
    team = Team(args.team, digest(key), priority=args.priority,
                requests_per_minute=args.rpm, tokens_per_day=args.tokens_per_day,
                models=tuple(args.models or ()), max_tokens=args.max_tokens)
    store.with_team(team).save(args.keys)
    print(f"Clave del equipo {team.name} (se muestra una sola vez): {key}")


PERSON_STATES = dict(active="activa", pending="pendiente", reissuing="clave en camino",
                     revoked="revocada")


def cmd_people(args) -> None:
    people = People(Database(args.db))
    if args.action == "list":
        for p in people.all():
            status = PERSON_STATES[p.status]
            print(f"{p.id}\t{p.name}\t{p.team}\t{p.node_id or '-'}\t{status}")
        return
    audit = AuditLog(args.audit)
    if args.action == "add":
        if not valid_team_name(args.team):
            raise SystemExit("--team: minúsculas, números, - _ . (hasta 32)")
        person, key = people.add(args.name, args.team)
        audit.record("admin_person_added", person=person.id, name=person.name, team=person.team)
        print(f"{person.id}: clave personal de {person.name} (se muestra una sola vez): {key}")
    elif args.action == "revoke":
        try:
            person = people.revoke(args.name)
        except KeyError:
            raise SystemExit(f"No existe {args.name}") from None
        audit.record("admin_revoke", person=person.id, name=person.name)
        print(f"Clave de {person.name} revocada")
    elif args.action == "approve":
        try:
            person = people.approve(args.name)
        except KeyError:
            raise SystemExit(f"No existe {args.name}") from None
        except ValueError as exc:
            raise SystemExit(str(exc)) from None
        audit.record("admin_approve", person=person.id, name=person.name, node=person.node_id)
        print(f"{person.name} aprobada: su Mac recibe la clave en el próximo heartbeat")
    elif args.action == "key":
        try:
            key = people.rotate(args.name)
        except KeyError:
            raise SystemExit(f"No existe {args.name}") from None
        audit.record("admin_key_rotated", person=args.name)
        print(f"Nueva clave de {args.name} (se muestra una sola vez; la anterior ya no sirve): "
              f"{key}")


def cmd_audit(args) -> None:
    ok, count, problem = verify(args.audit)
    print(f"{count} registros {'íntegros' if ok else 'con problemas: ' + problem}")
    if not ok:
        raise SystemExit(1)


def build_membership(config: dict, args) -> Membership:
    membership = Membership()
    c = config["coordinator"]
    membership.add_static(c["id"], "local", int(c["memory_gb"] * GiB), c.get("label"))
    if getattr(args, "local_nodes", 0):
        per = config.get("local_memory_gb", 1.0)
        for i in range(1, args.local_nodes + 1):
            membership.add_static(f"local{i}", "local", int(per * GiB), f"proceso local {i}")
        return membership
    for n in config.get("nodes", []):
        membership.add_static(n["id"], n["host"], int(n["memory_gb"] * GiB), n.get("label"))
    return membership


def build_chain(config: dict, args):
    coordinator = config["coordinator"]["id"]
    if args.simulate:
        from .simulated import SimulatedFactory, WordTokenizer, fallback_spec, office_spec
        primary = SimulatedFactory(office_spec(), step_s=args.sim_step_s, build_s=1.0)
        fallback = SimulatedFactory(fallback_spec(), step_s=args.sim_step_s / 2, build_s=0.5)
        fallback.unplugged = primary.unplugged  # one office, one set of unplugged Macs
        return [primary, fallback], WordTokenizer(), primary
    from elastic.prefix import public_chat_prefix
    from .mlx_engine import HubShards, LocalShards, MlxFactory, MlxTokenizer, spec_for
    chain = []
    tokenizer = None
    for name in [args.model, *args.fallback]:
        if name in ("qwen72", "gemma31"):
            shards = HubShards(name)
        else:
            from elastic.checkpoint import resolve
            shards = LocalShards(resolve(name))
        draft = Path(args.draft) if args.draft and not chain else None
        drafter_bytes = int(1.2 * GiB) if draft else 0
        spec = spec_for(Path(name).name, shards, drafter_bytes=drafter_bytes)
        if tokenizer is None:
            tokenizer = MlxTokenizer(shards.folder, shards.config["eos_token_id"])
            prefix = public_chat_prefix(tokenizer.encode_chat) if args.prefix_cache else ()
        chain.append(MlxFactory(spec, shards, coordinator=coordinator, draft_folder=draft,
                                k=args.k, mode=args.mode, public_prefix=prefix))
    return chain, tokenizer, None


def cmd_serve(args) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    config = load_config(args.config)
    membership = build_membership(config, args)
    chain, tokenizer, simulator = build_chain(config, args)
    coordinator = config["coordinator"]["id"]
    console = None
    if args.events:
        from .console import Console
        console = Console(args.events, tokenizer.decode, coordinator=coordinator,
                          show_text=args.show_text)
        membership.subscribe(console.node_changed)
        for node in membership.nodes():
            console.node_changed(node, None)
    runner = Runner(chain, membership, RunnerConfig(
        coordinator=coordinator, step_timeout_s=args.step_timeout,
        first_step_timeout_s=args.first_step_timeout), console=console)
    employee_team = config.get("employee_team", "oficina")
    if not valid_team_name(employee_team):
        raise SystemExit(f"employee_team inválido en {args.config}: {employee_team!r}")
    settings = Settings(default_max_tokens=args.max_tokens,
                        agent_token_sha256=config.get("agent_token_sha256", ""),
                        admin_key_sha256=config.get("admin_key_sha256", ""),
                        employee_team=employee_team,
                        issue_keys=bool(config.get("issue_keys", True)),
                        approve_new_people=bool(config.get("approve_new_people", True)))
    gateway = Gateway(keys=KeyStore.load(args.keys), limits=Limits(), audit=AuditLog(args.audit),
                      runner=runner, membership=membership, tokenizer=tokenizer,
                      settings=settings, console=console, db=Database(args.db))
    if not gateway.keys.teams:
        print("Aviso: no hay equipos. Creá una clave con: python -m gateway keys add <equipo>",
              file=sys.stderr)
    gateway.start()
    server = make_server(gateway, args.host, args.port, simulator=simulator)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    thread = threading.Thread(target=server.serve_forever, name="http", daemon=True)
    thread.start()
    print(f"Gateway en http://{args.host}:{args.port}/v1  (modelos: {', '.join(gateway.models())})",
          file=sys.stderr)
    print(f"Panel de administración: http://{args.host}:{args.port}/admin", file=sys.stderr)
    try:
        stop.wait()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        gateway.stop()
        if console:
            console.close()


def main(argv=None) -> None:
    p = argparse.ArgumentParser(prog="python -m gateway", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", type=Path, default=CONFIG)
    p.add_argument("--keys", type=Path, default=KEYS)
    p.add_argument("--audit", type=Path, default=AUDIT)
    p.add_argument("--db", type=Path, default=DB, help="personas, uso y tiempo de las Macs")
    sub = p.add_subparsers(dest="command", required=True)

    init = sub.add_parser("init", help="crear la configuración y los secretos")
    init.add_argument("--force", action="store_true")
    init.set_defaults(func=cmd_init)

    keys = sub.add_parser("keys", help="claves de los equipos")
    keys.add_argument("action", choices=("add", "list"))
    keys.add_argument("team", nargs="?")
    keys.add_argument("--priority", type=int, default=1, help="0 = interactivo, primero")
    keys.add_argument("--rpm", type=int, default=60)
    keys.add_argument("--tokens-per-day", type=int, default=500_000)
    keys.add_argument("--models", nargs="*")
    keys.add_argument("--max-tokens", type=int, default=0,
                      help="respuesta más larga por pedido (0 = el límite del gateway)")
    keys.set_defaults(func=cmd_keys)

    people = sub.add_parser("people", help="personas y sus claves personales")
    people.add_argument("action", choices=("add", "list", "approve", "revoke", "key"))
    people.add_argument("name", nargs="?",
                        help="nombre (add) o id de la persona (approve, revoke, key)")
    people.add_argument("--team", help="equipo; sus límites valen para la persona")
    people.set_defaults(func=cmd_people)

    audit = sub.add_parser("audit", help="verificar la cadena del registro de auditoría")
    audit.set_defaults(func=cmd_audit)

    serve = sub.add_parser("serve", help="servir la API compatible con OpenAI")
    serve.add_argument("--host", default="127.0.0.1", help="0.0.0.0 para la red de la oficina")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--simulate", action="store_true", help="Macs simuladas, sin MLX")
    serve.add_argument("--sim-step-s", type=float, default=0.15)
    serve.add_argument("--model", default="qwen72", help="qwen72, carpeta MLX o ID de Hugging Face")
    serve.add_argument("--fallback", nargs="*", default=[], help="modelos más chicos, en orden")
    serve.add_argument("--draft", help="carpeta MLX del drafter (mismo tokenizador)")
    serve.add_argument("--k", type=int, default=4)
    serve.add_argument("--mode", choices=("serial", "one", "branches"), default="branches")
    serve.add_argument("--prefix-cache", action=argparse.BooleanOptionalAction, default=True,
                       help="Preparar y reutilizar solo la cabecera pública del chat")
    serve.add_argument("--local-nodes", type=int, default=0,
                       help="en lugar de las Macs del config, N procesos locales (pruebas)")
    serve.add_argument("--max-tokens", type=int, default=256)
    serve.add_argument("--step-timeout", type=float, default=20.0)
    serve.add_argument("--first-step-timeout", type=float, default=180.0)
    serve.add_argument("--events", type=Path, default=EVENTS, help="JSONL para el tablero")
    serve.add_argument("--show-text", action="store_true",
                       help="mostrar prompts y respuestas en el tablero (demos); "
                            "por defecto el tablero solo ve puntos")
    serve.set_defaults(func=cmd_serve)

    args = p.parse_args(argv)
    if args.command == "keys" and args.action == "add" and not args.team:
        p.error("keys add requiere el nombre del equipo")
    if args.command == "people" and args.action != "list" and not args.name:
        p.error(f"people {args.action} requiere {'el nombre' if args.action == 'add' else 'el id'}")
    if args.command == "people" and args.action == "add" and not args.team:
        p.error("people add requiere --team")
    args.func(args)


if __name__ == "__main__":
    main()
