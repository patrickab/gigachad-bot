#!/usr/bin/env bash
# Runs the repo-map explorer with the given options. It also answers REPO_MAP_ALLOW_HOST, else `<name>.<tailnet>` of
# the machine file; without either, loopback names only.
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
machine_settings="$script_dir/../../../../../scripts/machine-settings.sh"

allowed_host="${REPO_MAP_ALLOW_HOST:-}"
if [[ -z $allowed_host ]]; then
    machine_name="$("$machine_settings" get name)"
    tailnet="$("$machine_settings" get tailnet)"
    allowed_host="${tailnet:+$machine_name.$tailnet}"
fi

# bun on cli.ts: an installed repo-map wrapper may add a --host of its own
exec bun "$script_dir/../cli.ts" "$@" ${allowed_host:+--allow-host "$allowed_host"}
