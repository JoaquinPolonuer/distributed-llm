#!/bin/sh
# Install the office agent on this Mac so it joins the pool whenever it is on.
#
#   curl -fsSL http://<gateway>:8000/install.sh | sh -s -- --join <token>
#   ./scripts/install-agent.sh --gateway http://<gateway>:8000 --join <token> --owner "Ana Pérez"
#   ./scripts/install-agent.sh --uninstall
#
# Installs a per-user LaunchAgent (starts at login, restarts if it stops).
# No sudo. For a fleet, IT ships the same files as a LaunchDaemon via MDM.
# The first heartbeat registers the owner (default: this macOS user's full
# name) and stores their personal key; their AI is then at
# http://127.0.0.1:8642/v1 whenever the Mac is on.
set -eu

LABEL="com.office-ai.agent"
APP="$HOME/Library/Application Support/OfficeAI"
STATE="$HOME/.office-ai"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
GATEWAY="${OFFICE_AI_GATEWAY:-}"
JOIN=""
NAME=""
OWNER=""

while [ $# -gt 0 ]; do
    case "$1" in
        --gateway) GATEWAY="$2"; shift 2 ;;
        --join) JOIN="$2"; shift 2 ;;
        --label) NAME="$2"; shift 2 ;;
        --owner) OWNER="$2"; shift 2 ;;
        --uninstall)
            launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
            rm -f "$PLIST"
            rm -rf "$APP"
            echo "Agente desinstalado. La identidad de esta Mac queda en $STATE."
            exit 0 ;;
        *) echo "Opción desconocida: $1" >&2; exit 2 ;;
    esac
done

[ "$(uname -sm)" = "Darwin arm64" ] || { echo "Se necesita una Mac con Apple Silicon" >&2; exit 1; }
[ -n "$GATEWAY" ] || { echo "Falta --gateway" >&2; exit 2; }
[ -n "$JOIN" ] || { echo "Falta --join" >&2; exit 2; }
[ -n "$OWNER" ] || OWNER="$(id -F 2>/dev/null || id -un)"
PYTHON="$(command -v python3 || true)"
[ -n "$PYTHON" ] && "$PYTHON" -c 'import sys; assert sys.version_info >= (3, 9)' 2>/dev/null \
    || { echo "Se necesita python3 (instalá las Command Line Tools: xcode-select --install)" >&2; exit 1; }

mkdir -p "$APP" "$STATE" "$(dirname "$PLIST")"
chmod 700 "$STATE"
# The agent's code: from this checkout if run from it, else from the gateway.
HERE=""
case "$0" in */install-agent.sh) HERE="$(cd "$(dirname "$0")" && pwd)" ;; esac
if [ -n "$HERE" ] && [ -d "$HERE/../nodeagent" ]; then
    rm -rf "$APP/nodeagent" && cp -R "$HERE/../nodeagent" "$APP/nodeagent"
else
    curl -fsSL "$GATEWAY/agent.tar.gz" | tar -xzf - -C "$APP"
fi

umask 077
# Merge: a reinstall keeps the personal key this Mac already received.
"$PYTHON" - "$STATE/config.json" "$GATEWAY" "$JOIN" "$OWNER" "$NAME" <<'EOF'
import json, os, sys
path, gateway, token, owner, label = sys.argv[1:6]
try:
    config = json.load(open(path))
except (OSError, ValueError):
    config = {}
config.update(gateway=gateway, join_token=token, owner=owner)
if label:
    config["label"] = label
tmp = path + ".install.tmp"  # replaced atomically: a running agent never reads half a file
with open(os.open(tmp, os.O_CREAT | os.O_WRONLY | os.O_TRUNC, 0o600), "w") as f:
    json.dump(config, f)
os.replace(tmp, path)
EOF
umask 022

# plistlib escapes the label and paths, whatever characters they contain.
"$PYTHON" - "$PLIST" "$LABEL" "$PYTHON" "$APP" "$STATE/agent.log" "$NAME" <<'EOF'
import plistlib, sys
plist, label, python, app, logfile, name = sys.argv[1:7]
args = [python, "-m", "nodeagent"] + (["--label", name] if name else [])
with open(plist, "wb") as f:
    plistlib.dump({"Label": label, "ProgramArguments": args, "WorkingDirectory": app,
                   "RunAtLoad": True, "KeepAlive": True, "ProcessType": "Background",
                   "StandardOutPath": logfile, "StandardErrorPath": logfile}, f)
EOF

# One heartbeat first: it checks the token and registers the owner (an admin approves
# them once in the panel; then the agent receives their key by itself).
if ! (cd "$APP" && "$PYTHON" -m nodeagent --once); then
    echo "El gateway rechazó esta Mac o no responde. Revisá el token y $STATE/agent.log" >&2
    exit 1
fi
launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$PLIST"
echo "Listo. Esta Mac se une al pool cada vez que se enciende. Registro: $STATE/agent.log"
echo "Tu IA, para cualquier programa compatible con OpenAI: http://127.0.0.1:8642/v1"
echo "(si la oficina aprueba altas a mano, funciona cuando un administrador te apruebe en el panel)"
