# `packages/harness-bridge/src/tools/index.ts`

Package entry of the tool server kit, which serves a consumer's own tools to agent threads.
Entry: The tool server kit, imported as `harness-bridge/tools`

Provides:
- The public surface of `harness-bridge/tools`: the server's creation and its types

Invariants:
- Built on the engine contract only: importing it loads no engine adapter

Facts:
- The MCP handling, token store and event streams are internal and not exported

## Directory

- [`packages/harness-bridge/src/tools/`](../tools.md)

## Imports

- [`packages/harness-bridge/src/tools/toolServer.ts`](toolServer.ts.md)
- [`packages/harness-bridge/src/tools/types.ts`](types.ts.md)
