# `scripts/machine-settings.sh`

Shell entry that prints this machine's settings, such as its name and core count, for scripts and services.

Consumes:
- bun on PATH
- packages/machine-settings, whose command does the work

Provides:
- All settings with value and source, one JSON object with --json, or one value with `get <entry>`
- Exit 2 with the reason on stderr for a refused machine file or a wrong argument

Facts:
- bun is started without .env and bunfig.toml of the caller's directory, which could name another machine file or break the start

## Directory

- [`scripts/`](../scripts.md)
