#!/usr/bin/env bash
# Opens a local port to the Tailnet over HTTPS, never to the public: tailscale-serve.sh <local-port> [https-port]
set -euo pipefail

if ! command -v tailscale >/dev/null 2>&1; then
    printf 'error: tailscale CLI is required; install it and join this node to the Tailnet first.\n' >&2
    exit 127
fi

if (($# < 1 || $# > 2)); then
    printf 'usage: %s <local-port> [https-port]\n' "${BASH_SOURCE[0]}" >&2
    printf '  backend: %s 8002, preview gate: %s 30185 8445\n' \
        "${BASH_SOURCE[0]}" "${BASH_SOURCE[0]}" >&2
    exit 2
fi

# --accept-app-caps (Tailscale v1.92+) forwards the host grant as the `Tailscale-App-Capabilities` header
exec tailscale serve --bg --https="${2:-443}" --accept-app-caps=gigachad.local/cap/host "http://127.0.0.1:${1}"
