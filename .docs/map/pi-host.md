# `pi-host`

pi-host: the Bun service holding the completion gateway, engine bridge, MCP tool server, user memory and browsers.

The backend reaches models, the agent engine, threads' tools and each thread's own browser (agent-browser) only through it; run-pi-host.sh (development) and deploy/run-production-pi-host.sh start it. It runs no agent sessions: those are threads in the engine GIGACHAD_ENGINE chooses (t3, or the Pi engine service), which load the Pi extensions pi-host ships so they resolve pi-host's packages.

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                        | Description |
| ------------------------------------------- | --- |
| [`extensions/`](pi-host/extensions.md)      | Pi extensions pi-host ships for the t3 engine's Pi threads: the gateway provider and the user memory prompt block. |
| [`src/`](pi-host/src.md)                    | Source of pi-host, the Bun service for the completion gateway, engine bridge, tool server, memory and browsers. |
| [`package.json`](pi-host/package.json.md)   | Manifest of pi-host, a member of the root bun workspace. |
| [`tsconfig.json`](pi-host/tsconfig.json.md) | ? |
