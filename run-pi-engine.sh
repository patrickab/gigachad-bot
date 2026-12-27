#!/usr/bin/env bash
# Starts the Pi engine: harness-bridge's long-lived Pi service, holding the Pi processes of every thread genai-host's
# engine bridge drives. Development and production always run it.
#
# - Runs genai-host's keeper (genai-host/src/engine/piService.ts), which starts the service through `connectPi` the way
#   harness-bridge documents it and stays running: the service lives where the keeper runs, never in genai-host
# - The service keeps the environment of whoever started it: its Pi processes reach genai-host's completion gateway through
#   PI_GATEWAY_URL and PI_GATEWAY_TOKEN, exported here (export_pi_gateway_environment in deploy/lib.sh)
# - Installs the bun workspace first when it is stale (install_workspace_deps), so a restart after a deploy runs the
#   harness-bridge the deploy brought
# - Runs as gigachad-bot-pi-engine.service in production, from run.sh in development when that unit is not installed
set -euo pipefail

root_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
source "$root_dir/deploy/lib.sh"
# The unit names its env file; development runs never read production's.
if [[ -n ${GIGACHAD_ENV_FILE+x} ]]; then
    source "$root_dir/deploy/load-env.sh"
fi

if ! command -v bun >/dev/null 2>&1; then
    printf 'bun not on PATH: the Pi engine cannot start\n' >&2
    exit 1
fi

install_workspace_deps
export_zk_root
export_pi_gateway_environment
# Which instance's performance records the service writes. As a unit (GIGACHAD_ENV_FILE set) it is production's.
perf_instance=dev
[[ -z ${GIGACHAD_ENV_FILE+x} ]] || perf_instance=production
export GIGACHAD_PERF_INSTANCE="${GIGACHAD_PERF_INSTANCE:-$perf_instance}"
cd -- "$root_dir/genai-host"
# Plain `bun`, not `bun run`: that would put node_modules/.bin first on PATH, which Pi's processes inherit.
exec bun src/engine/piService.ts
