# `genai-host/src`

Source of genai-host, the local service that gives the Python backend models, agent threads, agent tools and memory.

The Python backend cannot run models or agents itself, so it calls this service over the local machine.

At start, `server.ts` loads two access tokens, opens the tool server on a port of its own and connects it with the agent engine; it exits when Pi, the coding agent program, cannot be run or the tool server cannot open. From then on every request passes one check in `auth.ts`, which refuses browser origins and wrong tokens, and goes on to `gateway/`, `engine/`, `memory/` or `tools/`. Sandboxed agents and containers get only the weaker token, which opens the model gateway and nothing else. Small records, such as tool grants and applied thread setups, are kept in files written through `json.ts`, so they survive a restart.

## Boundaries

- Only local programs holding a token may call it; any request from a web page is refused, even with a valid token

## Where to change

- Change who may reach which route, or how the access tokens are made: `genai-host/src/auth.ts`
- Add a tool that agents can call: `genai-host/src/tools`
- Change how a role's setup reaches a running agent thread: `genai-host/src/engine`
- Add a route family or change what happens at start: `genai-host/src/server.ts`

## Parent

- [`genai-host/`](../genai-host.md)

## Contents

| Name                            | Description |
| ------------------------------- | --- |
| [`engine/`](src/engine.md)      | Connects the backend to the agent engine: starts agent threads by role, keeps their setup current and streams events. |
| [`gateway/`](src/gateway.md)    | Serves language models to the app through an OpenAI-style HTTP API: chat completions, model list and provider quota. |
| [`memory/`](src/memory.md)      | HTTP access for the app's Memory window, where the user browses and edits what the assistant remembers about them. |
| [`tools/`](src/tools.md)        | The tools gigachad gives its agents (browser, terminal, web search, secrets, memory and more) and the server for them. |
| [`auth.ts`](src/auth.ts.md)     | Access control of genai-host: creates its two bearer tokens and checks every request to its main port against them. |
| [`json.ts`](src/json.ts.md)     | Shared helpers of genai-host for checking JSON values and keeping small state files safely on disk. |
| [`server.ts`](src/server.ts.md) | Starts genai-host, the local service that gives the backend models, agent threads, agent tools and memory. |

## Entry points

- [`genai-host/src/server.ts`](src/server.ts.md) — genai-host service

## Imports from

- [`deploy/`](../deploy.md)
