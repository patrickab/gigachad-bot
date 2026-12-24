#!/usr/bin/env bash
# Runs the repo-map explorer for repo-map-explorer.service with the given options, plus the tailnet host it answers.
#
# - The host is REPO_MAP_ALLOW_HOST when set and not empty, else `<name>.<tailnet>` of the machine file
# - Without either the explorer answers loopback names only
# - A refused machine file ends the start with its message
# - Runs cli.ts with bun directly: an installed repo-map wrapper may add a --host of its own
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
machine_settings="$script_dir/../../../../../scripts/machine-settings.sh"

allowed_host="${REPO_MAP_ALLOW_HOST:-}"
if [[ -z $allowed_host ]]; then
    machine_name="$("$machine_settings" get name)"
    tailnet="$("$machine_settings" get tailnet)"
    allowed_host="${tailnet:+$machine_name.$tailnet}"
fi

exec bun "$script_dir/../cli.ts" "$@" ${allowed_host:+--allow-host "$allowed_host"}
