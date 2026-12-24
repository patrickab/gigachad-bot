# `packages/agent-factory/bunfig.toml`

Configures the Bun test runner to load the factory's shared test setup before every test file.

Consumes:
- `src/test-preload.ts`, the shared test setup

Provides:
- Tests of this package run with the shared setup already loaded

Facts:
- The preload path is written relative to this package's directory

## Directory

- [`packages/agent-factory/`](../agent-factory.md)
