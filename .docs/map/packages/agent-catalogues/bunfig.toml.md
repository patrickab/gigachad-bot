# `packages/agent-catalogues/bunfig.toml`

Bun test settings of agent-catalogues: gives each test run a temporary folder of its own.

Consumes:
- The test preload `test-run-folder.ts` of the machine-settings package, by relative path

Provides:
- A temp folder per test run, removed with the run

## Directory

- [`packages/agent-catalogues/`](../agent-catalogues.md)
