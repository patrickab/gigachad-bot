# `pi-host/src`

Source of pi-host, the Bun service for the completion gateway, engine bridge, tool server, memory and browsers.

server.ts serves every route behind one bearer and Origin check, plus a /health with the installed Pi's version for redeploy.sh, and serves the engine's event sockets and the thread browsers' stream sockets through one websocket handler. memory/ serves the Memory window's routes as a thin translation to memory-store's user_memory plugin. pi-host runs no agent sessions (threads run in the Pi engine service) and no factory action (the backend runs the factory CLI); it calls the factory CLI only for the grants of agent-factory's tool server. gateway/, engine/ and memory/ share only json.ts and auth.ts from the rest; tools/ also takes the roles folder and the thread record types from engine/.

## Parent

- [`pi-host/`](../pi-host.md)

## Contents

| Name                            | Description |
| ------------------------------- | --- |
| [`engine/`](src/engine.md)      | Serves the Pi engine, with moved and frozen threads, to the backend and turns a thread's place into its setup. |
| [`gateway/`](src/gateway.md)    | Serves model completions, the model list and provider quotas over HTTP, and holds the preview model pin. |
| [`memory/`](src/memory.md)      | ? |
| [`tools/`](src/tools.md)        | ? |
| [`auth.ts`](src/auth.ts.md)     | Loads pi-host's two bearer tokens and checks Origin and token on every request. |
| [`json.ts`](src/json.ts.md)     | JSON value checks and the file handling of pi-host's small state files, shared by every pi-host module. |
| [`server.ts`](src/server.ts.md) | pi-host's Bun HTTP+WS server entry: auth, then the gateway, engine, memory, tool server and browser stream routes. |

## Entry points

- [`pi-host/src/server.ts`](src/server.ts.md) — pi-host service
