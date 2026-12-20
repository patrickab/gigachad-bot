# `pi-host`

pi-host: the Bun service holding the completion gateway, the engine bridge, the MCP tool server and thread browsers.

The backend reaches models, the agent engine, threads' tools and each thread's own browser (agent-browser) only through it; run-pi-host.sh (development) and deploy/run-production-pi-host.sh start it. It runs no Pi sessions: those are threads in the t3 engine.

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                        | Description |
| ------------------------------------------- | --- |
| [`extensions/`](pi-host/extensions.md)      | Pi extensions pi-host ships for the t3 engine's Pi threads: the gateway provider every role loads. |
| [`src/`](pi-host/src.md)                    | Source of pi-host, the Bun service for the completion gateway, the engine bridge, the tool server and browser streams. |
| [`bun.lock`](pi-host/bun.lock.md)           | ? |
| [`package.json`](pi-host/package.json.md)   | ? |
| [`tsconfig.json`](pi-host/tsconfig.json.md) | ? |
