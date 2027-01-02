#!/usr/bin/env bash
# Starts production's genai-host with ~/.secrets and the environment file loaded. It shares development's token file and
# Pi's agent folder: one host user.
# The caller sets GENAI_HOST_PORT, GIGACHAD_TOOLS_PORT and GIGACHAD_BACKEND_URL to production's addresses.
set -euo pipefail

readonly script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
readonly repo_root="$(cd -- "${script_dir}/.." && pwd)"

if [[ -z ${GIGACHAD_ENV_FILE+x} ]]; then
    GIGACHAD_ENV_FILE="${XDG_CONFIG_HOME:-"$HOME/.config"}/gigachad-bot/env"
fi
source "${repo_root}/deploy/lib.sh"
# ~/.secrets first, so it wins over the environment file: the gateway reads API keys and GIGACHAD_TOOLS_TOKEN from it.
# Tool processes get only allow-listed variables (genai-host/src/tools/childEnv.ts), never these keys.
load_secrets
source "${repo_root}/deploy/load-env.sh"

exec "${repo_root}/run-genai-host.sh"
