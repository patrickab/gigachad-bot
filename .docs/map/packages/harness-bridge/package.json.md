# `packages/harness-bridge/package.json`

Manifest of the harness-bridge workspace package and its entry exports.

Consumes:
- @modelcontextprotocol/sdk

Provides:
- exports ., ./pi, ./conformance, ./tools; scripts types and test

Facts:
- No gates script: factory/gates.sh runs `bun run types` and `bun test --retry=1` for it

## Directory

- [`packages/harness-bridge/`](../harness-bridge.md)
