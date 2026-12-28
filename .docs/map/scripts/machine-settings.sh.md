# `scripts/machine-settings.sh`

Shell entry that prints this machine's settings, or whether it is short of CPU or memory, for other programs.

Consumes:
- bun on PATH
- packages/machine-settings, whose command does the work

Provides:
- All settings with value and source, one JSON object with --json, one value with `get <entry>`, or `true`/`false` with `scarce`
- Exit 2 with the reason on stderr for a refused machine file or a wrong argument

Facts:
- bun is started without .env and bunfig.toml of the caller's directory, which could name another machine file or break the start
- The backend's Python reader runs this script for settings and scarcity, so both output forms are parsed by a caller

## Directory

- [`scripts/`](../scripts.md)
