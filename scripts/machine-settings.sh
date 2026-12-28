#!/usr/bin/env bash
# Prints this machine's effective settings, one tab-separated line `<entry> <value> <source>` per entry.
#   --json        the same as one JSON object
#   get <entry>   one value alone, an empty line when it is unset
#   scarce        true or false: whether CPU or memory is scarce now
# Exit 2 with the reason on stderr for a refused machine file or a wrong argument. Needs only bun on PATH.
set -euo pipefail

root_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
# The caller's .env and bunfig.toml are kept out: they could name another machine file or break the start.
exec bun --no-env-file --config=/dev/null "$root_dir/packages/machine-settings/src/command.ts" "$@"
