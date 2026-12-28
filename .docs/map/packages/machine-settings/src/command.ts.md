# `packages/machine-settings/src/command.ts`

The command shell and Python callers use to read this machine's settings and whether it is scarce.

Consumes:
- The settings reader and the scarcity rule

Provides:
- A listing, `--json`, `get <entry>` and `scarce`; a refused machine file or wrong argument exits 2 with one line on stderr

Invariants:
- It runs without `node_modules`: it and what it imports may use only Bun and Node built-ins
- Shell and Python callers parse its output, so the formats are a contract

## Directory

- [`packages/machine-settings/src/`](../src.md)

## Imports

- [`packages/machine-settings/src/entries.ts`](entries.ts.md)
- [`packages/machine-settings/src/reader.ts`](reader.ts.md)
- [`packages/machine-settings/src/scarcity.ts`](scarcity.ts.md)
