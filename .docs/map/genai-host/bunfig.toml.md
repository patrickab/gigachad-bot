# `genai-host/bunfig.toml`

Bun settings for genai-host that give each test run a temporary folder of its own.

Consumes:
- The preload packages/machine-settings/src/test-run-folder.ts

Provides:
- Each `bun test` run of genai-host gets its own temp folder, removed with the run

## Directory

- [`genai-host/`](../genai-host.md)
