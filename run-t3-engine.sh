#!/usr/bin/env bash
# Starts the t3 engine: the gigachad t3 fork's headless server, which runs the agent threads pi-host's engine bridge
# drives. Commands as in the fork checkout's docs/gigachad/engine.md (setup, token, serve).
#
# - Fork checkout ${GIGACHAD_T3_DIR:-~/git/gigachad-t3code}, run with the Node and pnpm its package.json names
# - Loopback 127.0.0.1:${GIGACHAD_T3_PORT:-8310}, base dir ${XDG_STATE_HOME:-~/.local/state}/gigachad-bot/t3
# - Service token in ${XDG_STATE_HOME:-~/.local/state}/gigachad-bot/t3-engine.token (0600, one line): issued once,
#   re-issued only when the file is missing or empty; pi-host is its only reader
# - Its Pi children reach pi-host's completion gateway like pi-host's own children: PI_GATEWAY_URL and PI_GATEWAY_TOKEN
#   (the gateway-only token, read from pi-host's token file, created there the way pi-host creates it when missing) in
#   the engine's environment, which they inherit; the token never enters argv or the log. As the unit, the URL is
#   production's always-on pi-host (8301), otherwise ${PI_HOST_PORT:-8300}. A replaced token needs an engine restart
# - Idempotent: an engine already listening on the port is reused, not restarted (it holds running threads)
# - Runs as gigachad-bot-t3-engine.service in production, from run.sh in development when that unit is not installed
set -euo pipefail

root_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$root_dir/deploy/lib.sh"
# The unit names its env file; development runs never read production's.
if [[ -n ${GIGACHAD_ENV_FILE+x} ]]; then
    source "$root_dir/deploy/load-env.sh"
fi

t3_dir="${GIGACHAD_T3_DIR:-$HOME/git/gigachad-t3code}"
bind="127.0.0.1:${GIGACHAD_T3_PORT:-8310}"
state_dir="${XDG_STATE_HOME:-$HOME/.local/state}/gigachad-bot"
base_dir="$state_dir/t3"
token_file="$state_dir/t3-engine.token"
gateway_token_file="${PI_GATEWAY_TOKEN_FILE:-$state_dir/pi-gateway.token}"
if [[ -n ${GIGACHAD_ENV_FILE+x} ]]; then
    gateway_port="${PI_HOST_PORT:-8301}"
else
    gateway_port="${PI_HOST_PORT:-8300}"
fi
# The engine's default session TTL is 30 days; the token is issued once, so it must outlive any realistic uptime.
token_ttl=3650d

if [[ ! -f "$t3_dir/package.json" ]]; then
    printf 'No t3 fork checkout at %s: clone it there or set GIGACHAD_T3_DIR (development: GIGACHAD_T3=0 skips it)\n' \
        "$t3_dir" >&2
    exit 1
fi

if port_open "$bind"; then
    printf 'Reusing the t3 engine already listening on %s\n' "$bind"
    exit 0
fi

cd -- "$t3_dir"
node_version="$(python3 -c 'import json; print(json.load(open("package.json"))["engines"]["node"])')"
package_manager="$(python3 -c 'import json; print(json.load(open("package.json"))["packageManager"])')"
mise install --quiet "node@$node_version"
node_bin="$(mise where "node@$node_version")/bin/node"

# Install when the dependencies are missing or older than the lockfile.
if [[ ! -e node_modules/.modules.yaml || pnpm-lock.yaml -nt node_modules/.modules.yaml ]]; then
    printf 'Installing t3 engine deps\n'
    mise exec "node@$node_version" "$package_manager" -- pnpm install --frozen-lockfile
    touch node_modules/.modules.yaml
fi

"$node_bin" packages/gigachad-engine/src/setup.ts --base-dir "$base_dir"

if [[ ! -s "$token_file" ]]; then
    printf 'Issuing the t3 engine token to %s\n' "$token_file"
    # The command's output ends in a blank line; the substitution drops it, the file holds the token line only.
    token="$("$node_bin" apps/server/src/bin.ts auth session issue --base-dir "$base_dir" --token-only \
        --label gigachad-backend --ttl "$token_ttl")"
    mkdir -p "$state_dir"
    # Written beside the target and moved into place, so a reader never sees a partial token.
    issued_token_file="$(umask 077 && mktemp "$token_file.XXXXXX")"
    printf '%s\n' "$token" >"$issued_token_file"
    mv -f "$issued_token_file" "$token_file"
fi

if [[ ! -s "$gateway_token_file" ]]; then
    mkdir -p "$state_dir"
    # Exclusive and 0600 from the first byte, like pi-host's loadToken: whichever starts first creates it, the other reads it.
    (umask 077 && set -o noclobber && printf '%s\n' "$(python3 -c 'import secrets; print(secrets.token_hex(32))')" >"$gateway_token_file") 2>/dev/null || true
fi
# pi-host may have created the file without writing it yet: give it a moment, like its loadToken
for _ in 1 2 3 4 5 6 7 8 9 10; do
    [[ -s "$gateway_token_file" ]] && break
    sleep 0.1
done
gateway_token="$(<"$gateway_token_file")"
if [[ -z $gateway_token ]]; then
    printf 'The gateway token file %s is empty: delete it to create a new token\n' "$gateway_token_file" >&2
    exit 1
fi
export PI_GATEWAY_URL="http://127.0.0.1:$gateway_port/v1"
export PI_GATEWAY_TOKEN="$gateway_token"

printf 'Starting the t3 engine on %s\n' "$bind"
export T3CODE_TELEMETRY_ENABLED=false
# The fork's live mode streams text as the harness writes it, instead of upstream's finished paragraphs every 400 ms.
export T3_RESPONSE_STREAMING=live
exec "$node_bin" apps/server/src/bin.ts serve --host "${bind%%:*}" --port "${bind##*:}" --base-dir "$base_dir"
