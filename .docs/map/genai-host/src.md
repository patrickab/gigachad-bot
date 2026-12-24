# `genai-host/src`

?

## Parent

- [`genai-host/`](../genai-host.md)

## Contents

| Name                            | Description |
| ------------------------------- | --- |
| [`engine/`](src/engine.md)      | ? |
| [`gateway/`](src/gateway.md)    | ? |
| [`memory/`](src/memory.md)      | ? |
| [`tools/`](src/tools.md)        | ? |
| [`auth.ts`](src/auth.ts.md)     | Access control of genai-host: creates its two bearer tokens and checks every request against them. |
| [`json.ts`](src/json.ts.md)     | Shared helpers of genai-host for checking JSON values and keeping small state files safely on disk. |
| [`server.ts`](src/server.ts.md) | Starts genai-host, the local service that gives the backend models, agent threads, agent tools and memory. |

## Entry points

- [`genai-host/src/server.ts`](src/server.ts.md) — genai-host service
