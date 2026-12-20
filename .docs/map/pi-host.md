# `pi-host`

pi-host: the Bun service holding the completion gateway, the engine bridge to the t3 engine and the MCP tool server.

The backend reaches models, the agent engine and threads' tools only through it; run-pi-host.sh (development) and deploy/run-production-pi-host.sh start it. It runs no Pi sessions: those are threads in the t3 engine.

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                        | Description |
| ------------------------------------------- | --- |
| [`extensions/`](pi-host/extensions.md)      | Pi extensions pi-host ships for the t3 engine's Pi threads: the gateway provider every role loads. |
| [`src/`](pi-host/src.md)                    | Source of pi-host, the Bun service for the completion gateway, the engine bridge and the tool server. |
| [`bun.lock`](pi-host/bun.lock.md)           | ? |
| [`package.json`](pi-host/package.json.md)   | ? |
| [`tsconfig.json`](pi-host/tsconfig.json.md) | ? |
