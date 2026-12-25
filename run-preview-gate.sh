#!/usr/bin/env bash
# Serves the factory preview gate (previewGate in deploy/addresses.json), the one address a browser reaches every factory preview through
# (src/backend/preview_gate.py).
#
#   (no argument)  development: the local dev login passes, like the backend run-backend.sh starts
#   --prod         only Tailnet logins granted the host capability pass, Tailscale Serve's previewGate port points here
#
# Idempotent: a gate already listening on the port is reused. The host names it answers to come from GIGACHAD_CORS_ORIGINS of the
# environment file (deploy/load-env.sh) and from the machine settings, which need bun.
set -euo pipefail

root_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$root_dir/deploy/lib.sh"
source "$root_dir/deploy/load-env.sh"
# The unit has systemd's bare PATH: bun is behind the mise shims or in linuxbrew, as in run-backend.sh.
export PATH="$HOME/.local/share/mise/shims:$HOME/.local/bin:/home/linuxbrew/.linuxbrew/bin:$PATH"
gate_host="$(address shared previewGate host)"
gate_port="$(address shared previewGate port)"

case "${1:-}" in
    '')
        export GIGACHAD_ENV=development
        export GIGACHAD_DEV_USER="$(whoami)"
        ;;
    --prod) export GIGACHAD_ENV=production ;;
    *)
        printf 'usage: %s [--prod]\n' "${BASH_SOURCE[0]}" >&2
        exit 2
        ;;
esac

if port_open "$gate_host:$gate_port"; then
    printf 'Reusing the preview gate already listening on %s:%s\n' "$gate_host" "$gate_port"
    exit 0
fi
exec "$root_dir/.venv/bin/uvicorn" backend.preview_gate:app --app-dir "$root_dir/src" --host "$gate_host" --port "$gate_port" --no-access-log --timeout-graceful-shutdown 3
