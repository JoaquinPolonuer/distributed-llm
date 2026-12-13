"""Stage dashboard for distributed inference.

    python -m dashboard                         # follow .cluster/live.jsonl
    python -m dashboard --replay ensayo.jsonl   # replay a recorded run
    python -m dashboard --demo                  # simulated data, labeled as such
"""
import argparse
import sys
import webbrowser
from pathlib import Path

from .receipt import ReceiptBook, Tariff
from .server import Hub, serve
from .sources import follow, replay, simulate
from .state import Dashboard

# 72B alone on the same three Macs (agents/resumen.md, 13 Dec 2026).
BASELINE_TPS = 2.97


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = p.add_mutually_exclusive_group()
    source.add_argument("--events", type=Path, default=Path(".cluster/live.jsonl"),
                        help="Archivo JSONL que escribe elastic.live (se sigue en vivo)")
    source.add_argument("--replay", type=Path, help="Repetir una corrida grabada")
    source.add_argument("--demo", action="store_true", help="Datos simulados para ensayar")
    p.add_argument("--speed", type=float, default=1.0, help="Velocidad de --replay")
    p.add_argument("--loop", action="store_true", help="Repetir --replay sin fin")
    p.add_argument("--baseline", type=float, default=BASELINE_TPS,
                   help="tok/s del 72B solo, para el factor de aceleración (0 lo oculta)")
    p.add_argument("--kwh-price", type=float, default=Tariff.usd_per_kwh,
                   help="USD por kWh para el costo de luz de cada recibo")
    p.add_argument("--team", default=Tariff.default_team,
                   help="Equipo para las respuestas que no traen uno")
    p.add_argument("--host", default="127.0.0.1",
                   help="0.0.0.0 para abrirlo desde otra computadora de la red")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--open", action="store_true", help="Abrir el navegador")
    args = p.parse_args(argv)
    if args.speed <= 0 or args.baseline < 0 or args.kwh_price < 0:
        p.error("--speed debe ser positiva y --baseline y --kwh-price no negativos")
    if args.replay and not args.replay.is_file():
        p.error(f"No existe {args.replay}")

    tariff = Tariff(usd_per_kwh=args.kwh_price, default_team=args.team)
    hub = Hub(Dashboard(baseline_tps=args.baseline or None, receipts=ReceiptBook(tariff)),
              "replay" if args.replay else "demo" if args.demo else "live")
    if args.replay:
        lines = replay(args.replay, hub.stop, speed=args.speed, loop=args.loop)
        what = f"repitiendo {args.replay}"
    elif args.demo:
        lines = simulate(hub.stop)
        what = "datos SIMULADOS"
    else:
        lines = follow(args.events, hub.stop)
        what = f"siguiendo {args.events}"
    server = serve(hub, args.host, args.port)
    url = f"http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{server.server_port}/"
    hub.start(lines)
    print(f"Tablero en {url} · {what}. Ctrl-C para salir.", file=sys.stderr)
    if args.open:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        hub.stop.set()
        server.server_close()


if __name__ == "__main__":
    main()
