# `genai-host/package.json`

Package manifest of genai-host: its dependencies and its start, test and type-check commands.

Consumes:
- The workspace packages agent-catalogues, completion-bridge, harness-bridge, machine-settings and memory-store from packages/, agent-definitions from agents/ and perf from the repository root
- The root bun workspace, which holds the lockfile and installs the packages

Provides:
- The dependencies that genai-host, its Pi extensions and the repository's pi-extensions compile against, except `@earendil-works/pi-tui`, which pi-extensions imports and packages/agent-factory declares

Facts:
- The Pi packages are declared as `*`: this file does not decide their version
- A newer timestamp on this file than on the root node_modules makes the launchers reinstall the workspace
- Type checks call TypeScript 7 by path (`../node_modules/typescript-7/bin/tsc`), not plain `tsc`

## Directory

- [`genai-host/`](../genai-host.md)
