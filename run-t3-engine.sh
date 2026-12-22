#!/usr/bin/env bash
# Starts the t3 engine: the gigachad t3 fork's headless server, which runs the agent threads pi-host's engine bridge
# drives. Commands as in the fork checkout's docs/gigachad/engine.md (setup, token, serve).
#
# - Fork checkout ${GIGACHAD_T3_DIR:-~/git/gigachad-t3code}, run with the Node and pnpm its package.json names
# - Loopback 127.0.0.1:${GIGACHAD_T3_PORT:-8310}, base dir ${XDG_STATE_HOME:-~/.local/state}/gigachad-bot/t3
# - Service token in ${XDG_STATE_HOME:-~/.local/state}/gigachad-bot/t3-engine.token (0600, one line): issued once,
#   re-issued only when the file is missing or empty; pi-host is its only reader
# - Its Pi children reach pi-host's completion gateway like pi-host's own children: PI_GATEWAY_URL and PI_GATEWAY_TOKEN
#   in the engine's environment, which they inherit (export_pi_gateway_environment in deploy/lib.sh)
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

export_pi_gateway_environment

printf 'Starting the t3 engine on %s\n' "$bind"
export T3CODE_TELEMETRY_ENABLED=false
# The fork's live mode streams text as the harness writes it, instead of upstream's finished paragraphs every 400 ms.
export T3_RESPONSE_STREAMING=live
exec "$node_bin" apps/server/src/bin.ts serve --host "${bind%%:*}" --port "${bind##*:}" --base-dir "$base_dir"
