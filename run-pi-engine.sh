#!/usr/bin/env bash
# Starts the Pi engine, the long-lived service that runs the Pi processes of every agent thread, and keeps running.
#
# - The service keeps the environment it was started with, PI_GATEWAY_URL and PI_GATEWAY_TOKEN included
# - GIGACHAD_ENV_FILE, set by the systemd unit, is loaded and records performance as production's;
#   GIGACHAD_PERF_INSTANCE overrides that
# - Installs a stale bun workspace first, so a restart after a deploy runs the new code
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
export_zettelkasten_root
export_pi_gateway_environment
perf_instance=dev
[[ -z ${GIGACHAD_ENV_FILE+x} ]] || perf_instance=production
export GIGACHAD_PERF_INSTANCE="${GIGACHAD_PERF_INSTANCE:-$perf_instance}"
cd -- "$root_dir/genai-host"
# Not `bun run`: it would put node_modules/.bin first on the PATH Pi's processes inherit
exec bun src/engine/piService.ts
