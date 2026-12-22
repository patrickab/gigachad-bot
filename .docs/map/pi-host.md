# `pi-host`

pi-host: the Bun service holding the completion gateway, engine bridge, MCP tool server, user memory and browsers.

The backend reaches models, the agent engine, threads' tools and each thread's own browser (agent-browser) only through it; run-pi-host.sh (development) and deploy/run-production-pi-host.sh start it. It runs no Pi sessions: those are threads in the t3 engine, which load the Pi extensions pi-host ships so they resolve pi-host's packages.

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                        | Description |
| ------------------------------------------- | --- |
| [`extensions/`](pi-host/extensions.md)      | Pi extensions pi-host ships for the t3 engine's Pi threads: the gateway provider and the user memory prompt block. |
| [`scripts/`](pi-host/scripts.md)            | One-off maintenance scripts for pi-host that the owner runs by hand with bun. |
| [`src/`](pi-host/src.md)                    | Source of pi-host, the Bun service for the completion gateway, engine bridge, tool server, memory and browsers. |
| [`bun.lock`](pi-host/bun.lock.md)           | ? |
| [`package.json`](pi-host/package.json.md)   | ? |
| [`tsconfig.json`](pi-host/tsconfig.json.md) | ? |
