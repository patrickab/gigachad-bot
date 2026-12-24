#!/usr/bin/env bash
# Prints every setting of this machine, its effective value and where it comes from: one line `<entry> <value> <source>` per
# entry, tab-separated.
#   --json        the same as one JSON object
#   get <entry>   one value alone, an empty line when it is unset
# Exit 2 with the reason on stderr for a refused machine file or a wrong argument.
#
# - packages/machine-settings does the work; its README describes the file
# - Needs only bun on PATH. The .env and bunfig.toml of the caller's directory are kept out: they could name another
#   machine file or break the start
set -euo pipefail

root_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec bun --no-env-file --config=/dev/null "$root_dir/packages/machine-settings/src/command.ts" "$@"
