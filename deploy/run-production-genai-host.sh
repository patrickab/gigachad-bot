#!/usr/bin/env bash
# Production genai-host (run-genai-host.sh): the completion gateway, usage service and engine bridge of the production
# backend, on 127.0.0.1:$GENAI_HOST_PORT (gigachad-bot-genai-host.service sets 8301, development's genai-host holds
# 8300). It shares development's token file and ~/.pi/agent: one host user. Its tool server listens on $GIGACHAD_TOOLS_PORT (the unit sets 8321)
# and calls the production backend at $GIGACHAD_BACKEND_URL (the unit sets :8002).
set -euo pipefail

readonly script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
readonly repo_root="$(cd -- "${script_dir}/.." && pwd)"

if [[ -z ${GIGACHAD_ENV_FILE+x} ]]; then
    GIGACHAD_ENV_FILE="${XDG_CONFIG_HOME:-"$HOME/.config"}/gigachad-bot/env"
fi
source "${repo_root}/deploy/lib.sh"
# Like run.sh, ~/.secrets first: the gateway's API-key providers read their keys from genai-host's environment. Tool
# processes get only genai-host's child allowlist (M6), never these keys. ~/.secrets also carries GIGACHAD_TOOLS_TOKEN, terminal
# Pi's fixed tool-server token; a missing one leaves the tool server without it.
load_secrets
source "${repo_root}/deploy/load-env.sh"

exec "${repo_root}/run-genai-host.sh"
