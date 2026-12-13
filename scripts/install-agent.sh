#!/bin/sh
# Install the office agent on this Mac so it joins the pool whenever it is on.
#
#   curl -fsSL http://<gateway>:8000/install.sh | sh -s -- --join <token>
#   ./scripts/install-agent.sh --gateway http://<gateway>:8000 --join <token>
#   ./scripts/install-agent.sh --uninstall
#
# Installs a per-user LaunchAgent (starts at login, restarts if it stops).
# No sudo. For a fleet, IT ships the same files as a LaunchDaemon via MDM.
set -eu

LABEL="com.office-ai.agent"
APP="$HOME/Library/Application Support/OfficeAI"
STATE="$HOME/.office-ai"
PLIST="$HOME/Library/LaunchAgents/$LABEL.plist"
GATEWAY="${OFFICE_AI_GATEWAY:-}"
JOIN=""
NAME=""

while [ $# -gt 0 ]; do
    case "$1" in
        --gateway) GATEWAY="$2"; shift 2 ;;
        --join) JOIN="$2"; shift 2 ;;
        --label) NAME="$2"; shift 2 ;;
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
"$PYTHON" - "$STATE/config.json" "$GATEWAY" "$JOIN" <<'EOF'
import json, sys
path, gateway, token = sys.argv[1:4]
json.dump({"gateway": gateway, "join_token": token}, open(path, "w"))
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

launchctl bootout "gui/$(id -u)/$LABEL" 2>/dev/null || true
launchctl bootstrap "gui/$(id -u)" "$PLIST"
if ! (cd "$APP" && "$PYTHON" -m nodeagent --once); then
    echo "El gateway rechazó esta Mac o no responde. Revisá el token y $STATE/agent.log" >&2
    exit 1
fi
echo "Listo. Esta Mac se une al pool cada vez que se enciende. Registro: $STATE/agent.log"
