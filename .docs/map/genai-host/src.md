# `genai-host/src`

Source of genai-host, the local service that gives the Python backend models, agent threads, agent tools and memory.

The Python backend reaches language models and coding agents through this service instead of running them itself. It is also where agent threads get the app's own tools, such as browser, terminal and web search.

At start, `server.ts` loads two access tokens, opens the tool server on a port of its own and connects it with the agent engine; it exits when Pi, the coding agent program, cannot be run or the tool server cannot open. From then on every request to the main port passes one check in `auth.ts`, which refuses browser origins and wrong tokens, before a route answers it, among them those of `gateway/`, `engine/`, `memory/`, `zettelkasten/` (the user's notes) and `tools/`. The agent engine's Pi processes and the backend's web research are handed only the weaker token, which opens the model gateway and nothing else; the token files and the state folder they lie in are shared with the Python backend and the deploy scripts. The agent engine is kept running by a separate process, so a restart of genai-host does not end running agent turns, unless `GIGACHAD_ENGINE_DIR` gives genai-host an engine of its own. Small records, such as factory grants and applied thread setups, lie in files and survive that restart too. genai-host runs the agent factory's command line for those grants and to have the factory's explainer check reported findings or clean up a repository's findings. `explorations.ts` serves the app's Findings panel, `library.ts` the store of installable agents, skills and connectors (MCP servers that agents name), and `logins.ts` the one sign-in flow for everything that needs a login.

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

| Name                                            | Description |
| ----------------------------------------------- | --- |
| [`engine/`](src/engine.md)                      | Connects the backend to the agent engine: starts agent threads by role, keeps their setup current and streams events. |
| [`gateway/`](src/gateway.md)                    | Serves language models to the app through an OpenAI-style HTTP API: chat completions, model list and provider quota. |
| [`memory/`](src/memory.md)                      | HTTP access for the app's Memory window, where the user browses and edits what the assistant remembers about them. |
| [`tools/`](src/tools.md)                        | The tools gigachad gives its agents (browser, terminal, web search, notes, memory and more) and the server for them. |
| [`zettelkasten/`](src/zettelkasten.md)          | Stores and searches the user's notes (zettelkasten), Markdown files on disk, and serves them to the app. |
| [`answer-schemas.ts`](src/answer-schemas.ts.md) | The shapes of the answers genai-host gives the backend. `PYTHON_MODELS` names those the backend's Python models are… |
| [`auth.ts`](src/auth.ts.md)                     | Access control of genai-host: creates its two bearer tokens and checks every request to its main port against them. |
| [`explainers.ts`](src/explainers.ts.md)         | Lets genai-host wake the agent factory's finding explainer or request a clean-up of a repository's findings. |
| [`explorations.ts`](src/explorations.ts.md)     | HTTP routes of the app's Findings panel, answered from memory-store's exploration library. |
| [`factoryCli.ts`](src/factoryCli.ts.md)         | Runs actions of the agent factory through its command line, for factory grants and finding explainers. |
| [`json.ts`](src/json.ts.md)                     | Shared helpers of genai-host for checking JSON values, naming caught errors and safely keeping small state files. |
| [`library.ts`](src/library.ts.md)               | Serves the store over HTTP: searches, installs and removes agents, skills and connectors. |
| [`logins.ts`](src/logins.ts.md)                 | HTTP routes that list, sign in to and sign out of everything that needs a login, through one flow of questions. |
| [`server.ts`](src/server.ts.md)                 | Starts genai-host, the local service that gives the backend models, agent threads, agent tools and memory. |

## Entry points

- [`genai-host/src/server.ts`](src/server.ts.md) — genai-host service

## Imports from

- [`deploy/`](../deploy.md)

## Imported by

- [`genai-host/extensions/`](extensions.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`errorMessage`](src/json.ts.md#interface-errorMessage) | function | ×1 | ×1 |  | `genai-host/src/json.ts:20-22` |
| [`withUnreadMark`](src/zettelkasten/noteFile.ts.md#interface-withUnreadMark) | function | ×1 | ×1 | `source` marked as unread, the rest of it unchanged; a header that holds no entries is left alone. | `genai-host/src/zettelkasten/noteFile.ts:21-29` |
| [`zettelkastenDir`](src/zettelkasten/noteFile.ts.md#interface-zettelkastenDir) | constant | ×1 | ×1 | "ZK" is short for zettelkasten, German for a box of linked notes. | `genai-host/src/zettelkasten/noteFile.ts:12` |

**`errorMessage`** · `genai-host/src/json.ts:20-22` · function · ×1 files · ×1 uses

```ts
export function errorMessage(error: unknown): string
```

**`withUnreadMark`** · `genai-host/src/zettelkasten/noteFile.ts:21-29` · function · ×1 files · ×1 uses

```ts
export function withUnreadMark(source: string): string
```

`source` marked as unread, the rest of it unchanged; a header that holds no entries is left alone.

**`zettelkastenDir`** · `genai-host/src/zettelkasten/noteFile.ts:12` · constant · ×1 files · ×1 uses

```ts
export const zettelkastenDir
```

"ZK" is short for zettelkasten, German for a box of linked notes.
