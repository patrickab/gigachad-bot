# `genai-host/src`

Source of genai-host, the local service that gives the Python backend models, agent threads, agent tools and memory.

The Python backend reaches language models and coding agents through this service instead of running them itself. It is also where agent threads get the app's own tools, such as browser, terminal and web search.

At start, `server.ts` loads two access tokens, opens the tool server on a port of its own and connects it with the agent engine; it exits when Pi, the coding agent program, cannot be run or the tool server cannot open. From then on every request to the main port passes one check in `auth.ts`, which refuses browser origins and wrong tokens, before a route answers it, among them those of `gateway/`, `engine/`, `memory/`, `zettelkasten/` (the user's notes) and `tools/`. The agent engine's Pi processes and the backend's web research are handed only the weaker token, which opens the model gateway and nothing else. The agent engine is kept running by a separate process, so a restart of genai-host does not end running agent turns, unless `GIGACHAD_ENGINE_DIR` gives genai-host an engine of its own, which ends with its process group. Small records, such as factory grants and applied thread setups, lie in files and survive that restart too. For those grants genai-host runs the agent factory's command line, and also to have the factory's explainer, an agent that checks and explains findings, look at what a chat reported or clean up a repository's findings when the user asks for it in the Findings panel. `explorations.ts` serves that panel. `library.ts` serves the store: it joins what the catalogues of installable agents, skills and connectors (MCP servers that agents name) offer with what is installed, and installs, updates and removes it; the agents installed there are the ones `engine/` lets a thread choose. `logins.ts` runs the one sign-in flow for everything that needs a login, such as Pi's model providers, the installed connectors or a further Claude subscription, whose login the backend stores; the flows under way are held in memory only. `server.ts` itself answers the backend's requests to renew a login of Pi ahead of time, through the completion-bridge package. Started as the service, `server.ts` also turns on performance recording: engine calls and event-loop stalls are written as records, each request under the trace id it brought.

## Boundaries

- Only programs holding a token may call the main port; a request with a browser origin is refused, even with a valid token
- It listens on the local machine only, unless `GENAI_HOST_BIND_HOST` names another address
- Running completions belongs to the completion-bridge package, the memory's rules and storage to memory-store, reading the store's sources to agent-catalogues and keeping installed items to harness-bridge; this directory adds the HTTP side

## Where to change

- Change who may reach which route, or how the access tokens are made: `genai-host/src/auth.ts`
- Add a tool that agents can call: `genai-host/src/tools`
- Change how a role's setup reaches a running agent thread: `genai-host/src/engine`
- Add a route family or change what happens at start: `genai-host/src/server.ts`

## Parent

- [`genai-host/`](../genai-host.md)

## Contents

| Name                                              | Description |
| ------------------------------------------------- | --- |
| [`engine/`](src/engine.md)                        | Connects the backend to the agent engine: starts agent threads by role, keeps their setup current and streams events. |
| [`gateway/`](src/gateway.md)                      | Serves language models to the app through an OpenAI-style HTTP API: chat completions, model list and provider quota. |
| [`memory/`](src/memory.md)                        | HTTP access for the app's Memory window, where the user browses and edits what the assistant remembers about them. |
| [`tools/`](src/tools.md)                          | The tools gigachad gives its agents (browser, terminal, web search, secrets, memory and more) and the server for them. |
| [`zettelkasten/`](src/zettelkasten.md)            | ? |
| [`auth.ts`](src/auth.ts.md)                       | Access control of genai-host: creates its two bearer tokens and checks every request to its main port against them. |
| [`explainers.ts`](src/explainers.ts.md)           | The finding explainer as genai-host reaches it (contracts finding-explainer, findings-explainer): agent-factory runs… |
| [`explorations.ts`](src/explorations.ts.md)       | HTTP routes of the app's Findings panel, answered from memory-store's exploration library. |
| [`factoryCli.ts`](src/factoryCli.ts.md)           | Runs one agent-factory action through its command line, for the callers in genai-host. |
| [`json.ts`](src/json.ts.md)                       | Shared helpers of genai-host for checking JSON values and keeping small state files safely on disk. |
| [`library.ts`](src/library.ts.md)                 | Serves the store over HTTP: searches, installs and removes agents, skills and connectors. |
| [`logins.ts`](src/logins.ts.md)                   | The one sign-in flow for everything that needs a login (contracts sign-in, genai-host-routes). It knows no service:… |
| [`machineScarcity.ts`](src/machineScarcity.ts.md) | Whether this machine is scarce of CPU or memory, which ends what nobody uses early (thread browsers). The rule is the… |
| [`server.ts`](src/server.ts.md)                   | Starts genai-host, the local service that gives the backend models, agent threads, agent tools and memory. |

## Entry points

- [`genai-host/src/server.ts`](src/server.ts.md) — genai-host service

## Imports from

- [`deploy/`](../deploy.md)
