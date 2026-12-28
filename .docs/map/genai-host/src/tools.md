# `genai-host/src/tools`

The tools gigachad gives its agents (browser, terminal, web search, notes, memory and more) and the server for them.

Agent threads of every harness, and a Pi running in a terminal, get the app's own abilities from here over MCP, the protocol by which agents call external tools; chat completions, which have no agent thread, get a few of them. The directory also serves the live picture of an agent's browser to the user, who can take over control.

At start, `host.ts` launches one tool server with the tool modules listed in `index.ts` and the `intercom`, through which sessions message each other. A thread reaches it with a token bound to its session and role, a terminal Pi with one fixed token, and a chat's call passes through `chatTools.ts`, which lists the tools chats may use and gives more to a login with host access. The tools are written against the dependencies declared in `deps.ts`, which the host fulfils through the engine connection it is given; what a tool asks of the backend it asks itself, naming the route, over the one request function in `backend.ts`. The host also ends browsers and terminal processes: idle browsers after a while, both when their thread is deleted. Both outlive genai-host where it can reach systemd's user manager and are ended at its shutdown elsewhere. Terminal records, browser logins, bound tokens, messages between sessions and the finding categories each thread was shown lie on disk, so after a restart the agents keep their tools, still get their messages and still hear when a process ends. A note being written when genai-host restarts is lost; the next start reads the list of such notes from disk and tells the user and the agent. Secrets the user typed in are held in memory and are lost with it.

For the `intercom`, `intercom.ts` only says who can be messaged; harness-bridge stores and delivers the messages. What a deleted session never received goes back to its sender. When the stored messages cannot be opened, the tool server does not start.

A finding is a problem an agent noticed in a repository while working on something else. `findings.ts` stores it in that repository's log in the memory store, without the backend, through the same library the factory's agents report with. Unless the report repeats a finding that was dismissed or found not real, it then has the agent factory look for findings waiting to be explained, without waiting for that; a failure there is only logged.

## Boundaries

- The server opens no second engine connection: it uses the engine bridge's
- An agent asking for a secret gets only a handle or a name, never the value; tool modules reach secrets through the secret store, not through backend requests
- Processes started for agents get an allow-listed environment, never a copy of genai-host's own
- In genai-host only the browser sessions module starts agent-browser, the command-line tool that drives Chrome
- A tool every chat may use must not reach the host's own services or data, so a chat's page fetch reaches public addresses only
- genai-host imports no agent factory code: the limits on agent browsers are written out here and must match the factory's

## Where to change

- Add a new agent tool, also one that calls a new backend route: `genai-host/src/tools/index.ts`
- Offer a tool to chats, or change what a chat without host access gets: `genai-host/src/tools/chatTools.ts`
- Give tools something new from the engine: `genai-host/src/tools/deps.ts`, `genai-host/src/tools/host.ts`
- Change how it is decided which secrets a role may use, or when browsers and terminals end: `genai-host/src/tools/host.ts`
- Let agent-started processes see another environment variable: `genai-host/src/tools/childEnv.ts`
- Change how much CPU an agent's browser may use or how long it stays open: `genai-host/src/tools/browserSessions.ts`, `genai-host/src/tools/childEnv.ts`

## Parent

- [`genai-host/src/`](../src.md)

## Contents

| Name                                                | Description |
| --------------------------------------------------- | --- |
| [`backend.ts`](tools/backend.ts.md)                 | The one authenticated request function by which genai-host calls the Python backend, and the store of typed-in secrets. |
| [`browser.ts`](tools/browser.ts.md)                 | The agent tool that drives a thread's own Chrome browser: navigate, click, read pages and take screenshots. |
| [`browserSessions.ts`](tools/browserSessions.ts.md) | Runs one headless Chrome per agent thread through agent-browser: start, control hand-over, idle release, clean-up. |
| [`browserStream.ts`](tools/browserStream.ts.md)     | WebSocket route that streams a thread's browser live to the user's Browser panel and passes the user's input back. |
| [`chatTools.ts`](tools/chatTools.ts.md)             | Lets chat completions call a small set of the app's agent tools without an agent thread. |
| [`childEnv.ts`](tools/childEnv.ts.md)               | Decides what processes started by genai-host inherit: an environment without secrets, and a systemd scope of their own. |
| [`deps.ts`](tools/deps.ts.md)                       | Defines what every agent tool gets from genai-host: sessions, waking, publishing, secrets and calls to the backend. |
| [`edits.ts`](tools/edits.ts.md)                     | Exact text replacements by which an agent changes a text it wrote before (`plot.ts`, `widget.ts`) instead of sending it… |
| [`findings.ts`](tools/findings.ts.md)               | The `report_finding` tool of gigachad's MCP tool server: a chat reports what it noticed while working. |
| [`host.ts`](tools/host.ts.md)                       | Starts the MCP tool server that gives agent threads gigachad's own tools, and ends the sessions' browsers and terminals. |
| [`index.ts`](tools/index.ts.md)                     | The list of the agent tool modules genai-host's tool server offers, all but the `intercom` tool. |
| [`intercom.ts`](tools/intercom.ts.md)               | Decides which agent sessions can message each other through the `intercom` tool, and opens the store of their messages. |
| [`memory.ts`](tools/memory.ts.md)                   | The agent tools for the user's long-term memory: browse, read, remember and edit topics. |
| [`plot.ts`](tools/plot.ts.md)                       | The agent tool that draws an interactive Plotly figure, as numbered drafts first, then shown to the user. |
| [`plugins.ts`](tools/plugins.ts.md)                 | The agent tools that list a project's plugins and run their actions, the same ones the plugin pages use. |
| [`preview.ts`](tools/preview.ts.md)                 | The agent tool that opens a file of the thread's working directory in the user's file panel. |
| [`process.ts`](tools/process.ts.md)                 | The agent tool for long-running and interactive terminal processes in tmux, telling the agent when one ends. |
| [`publicFetch.ts`](tools/publicFetch.ts.md)         | `fetchPublic`: a GET that reaches the public internet only, for callers who may not read what this host can (chats). |
| [`runners.ts`](tools/runners.ts.md)                 | The `request_gpu_runner`, `request_cpu_runner` and `request_ci_runner` tools of gigachad's MCP tool server: a place for… |
| [`schedule.ts`](tools/schedule.ts.md)               | The `schedule_task`, `list_scheduled_tasks` and `delete_scheduled_task` tools of gigachad's MCP tool server: an agent… |
| [`secrets.ts`](tools/secrets.ts.md)                 | The agent tools that ask the user for a secret and list the secret names a role may use, never showing values. |
| [`web.ts`](tools/web.ts.md)                         | The agent tools for searching the web and reading a web page as Markdown. |
| [`widget.ts`](tools/widget.ts.md)                   | The agent tool that shows the user a small HTML page beside the chat, such as a chart or mock-up, and edits it. |
| [`workspace.ts`](tools/workspace.ts.md)             | The agent tools that have a thread's work reviewed and merged, hold that merge, or ask for a worktree to edit in. |
| [`zettelkasten.ts`](tools/zettelkasten.ts.md)       | The agent tools that search the user's notes (zettelkasten) and write new ones. |

## Imports from

- [`deploy/`](../../deploy.md)
- [`genai-host/src/`](../src.md)
- [`genai-host/src/engine/`](engine.md)
- [`genai-host/src/gateway/`](gateway.md)
- [`genai-host/src/zettelkasten/`](zettelkasten.md)

## Imported by

- [`genai-host/src/`](../src.md)
- [`genai-host/src/engine/`](engine.md)
- [`genai-host/src/gateway/`](gateway.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BackendRequest`](tools/backend.ts.md#interface-BackendRequest) | type | ×3 | ×3 | Calls `path` below `/api/internal/tools` and answers its JSON, undefined for an answer without content. | `genai-host/src/tools/backend.ts:49-53` |
| [`BackendError`](tools/backend.ts.md#interface-BackendError) | class | ×2 | ×3 | A backend answer other than success; `status` tells the cases of the contract apart, `detail` is the backend's text… | `genai-host/src/tools/backend.ts:28-36` |
| [`createBackendRequest`](tools/backend.ts.md#interface-createBackendRequest) | function | ×2 | ×2 |  | `genai-host/src/tools/backend.ts:55-69` |
| [`BROWSER_STREAM_PATH`](tools/browserStream.ts.md#interface-BROWSER_STREAM_PATH) | constant | ×1 | ×1 |  | `genai-host/src/tools/browserStream.ts:28` |
| [`BrowserStreamSessions`](tools/browserStream.ts.md#interface-BrowserStreamSessions) | type | ×1 | ×1 | The part of contract session-browser's `BrowserSessions` the stream route uses. | `genai-host/src/tools/browserStream.ts:34-48` |
| [`BrowserStreamSocketData`](tools/browserStream.ts.md#interface-BrowserStreamSocketData) | type | ×1 | ×2 | The data of one browser stream socket; its id is the control holder id it takes control with. | `genai-host/src/tools/browserStream.ts:51-70` |
| [`PLUGIN_TOOLS`](tools/plugins.ts.md#interface-PLUGIN_TOOLS) | constant | ×1 | ×2 |  | `genai-host/src/tools/plugins.ts:20` |
| [`TOOL_SERVER_STATE_PATH`](tools/host.ts.md#interface-TOOL_SERVER_STATE_PATH) | constant | ×1 | ×1 | The bound-token state file `startToolHost` uses by default. | `genai-host/src/tools/host.ts:54` |
| [`ToolHost`](tools/host.ts.md#interface-ToolHost) | type | ×1 | ×2 |  | `genai-host/src/tools/host.ts:101-108` |
| [`browserSessions`](tools/browserSessions.ts.md#interface-browserSessions) | constant | ×1 | ×2 | Production instance, lazy: starts nothing until first used. | `genai-host/src/tools/browserSessions.ts:130-134` |
| [`childEnv`](tools/childEnv.ts.md#interface-childEnv) | function | ×1 | ×1 | The allowlisted environment a child gets. Pi's own update check is off. | `genai-host/src/tools/childEnv.ts:44-53` |
| [`createBrowserStream`](tools/browserStream.ts.md#interface-createBrowserStream) | function | ×1 | ×1 |  | `genai-host/src/tools/browserStream.ts:106-275` |
| [`endSessionTerminals`](tools/process.ts.md#interface-endSessionTerminals) | function | ×1 | ×1 | `ProcessTools.endSession` of the production `terminal` tool. | `genai-host/src/tools/process.ts:125-127` |
| [`endTerminals`](tools/process.ts.md#interface-endTerminals) | function | ×1 | ×1 | End the tmux server at `tmuxSocketPath` and every process in it; no server running is fine. | `genai-host/src/tools/process.ts:130-132` |
| [`reportLostNotes`](tools/zettelkasten.ts.md#interface-reportLostNotes) | function | ×1 | ×1 | `ZettelkastenTools.reportLostNotes` of the production tools; call it once the tool server runs. | `genai-host/src/tools/zettelkasten.ts:70-72` |
| [`runningTerminal`](tools/process.ts.md#interface-runningTerminal) | function | ×1 | ×1 | Where the running processes of `session` can be attached to, null when none runs. | `genai-host/src/tools/process.ts:142-149` |
| [`startToolHost`](tools/host.ts.md#interface-startToolHost) | function | ×1 | ×1 |  | `genai-host/src/tools/host.ts:110-201` |
| [`threadPath`](tools/backend.ts.md#interface-threadPath) | function | ×1 | ×2 | The path of a thread's `route`, e.g. `workspace/review`. | `genai-host/src/tools/backend.ts:81-83` |
| [`toolsStateDir`](tools/process.ts.md#interface-toolsStateDir) | constant | ×1 | ×1 | The tool server's state (`terminal/`, `tool-server.json`): one per genai-host, so production sets its own. | `genai-host/src/tools/process.ts:79` |

**`BackendRequest`** · `genai-host/src/tools/backend.ts:49-53` · type · ×3 files · ×3 uses

```ts
export type BackendRequest
```

Calls `path` below `/api/internal/tools` and answers its JSON, undefined for an answer without content.

- `Answer` is the caller's word for what the route answers, unchecked
- Any status but success rejects with `BackendError`

**`BackendError`** · `genai-host/src/tools/backend.ts:28-36` · class · ×2 files · ×3 uses

```ts
export class BackendError extends Error
```

A backend answer other than success; `status` tells the cases of the contract apart, `detail` is the backend's text without the route.

**`createBackendRequest`** · `genai-host/src/tools/backend.ts:55-69` · function · ×2 files · ×2 uses

```ts
export function createBackendRequest(token: string, baseUrl: string = BACKEND_URL): BackendRequest
```

**`BROWSER_STREAM_PATH`** · `genai-host/src/tools/browserStream.ts:28` · constant · ×1 files · ×1 uses

```ts
export const BROWSER_STREAM_PATH
```

**`BrowserStreamSessions`** · `genai-host/src/tools/browserStream.ts:34-48` · type · ×1 files · ×1 uses

```ts
export type BrowserStreamSessions
```

The part of contract session-browser's `BrowserSessions` the stream route uses.

**`BrowserStreamSocketData`** · `genai-host/src/tools/browserStream.ts:51-70` · type · ×1 files · ×2 uses

```ts
export type BrowserStreamSocketData
```

The data of one browser stream socket; its id is the control holder id it takes control with.

**`PLUGIN_TOOLS`** · `genai-host/src/tools/plugins.ts:20` · constant · ×1 files · ×2 uses

```ts
export const PLUGIN_TOOLS: readonly string[]
```

**`TOOL_SERVER_STATE_PATH`** · `genai-host/src/tools/host.ts:54` · constant · ×1 files · ×1 uses

```ts
export const TOOL_SERVER_STATE_PATH
```

The bound-token state file `startToolHost` uses by default.

**`ToolHost`** · `genai-host/src/tools/host.ts:101-108` · type · ×1 files · ×2 uses

```ts
export type ToolHost
```

**`browserSessions`** · `genai-host/src/tools/browserSessions.ts:130-134` · constant · ×1 files · ×2 uses

```ts
export const browserSessions: AgentBrowser
```

Production instance, lazy: starts nothing until first used.

**`childEnv`** · `genai-host/src/tools/childEnv.ts:44-53` · function · ×1 files · ×1 uses

```ts
export function childEnv(extraNames: string[], env: NodeJS.ProcessEnv = process.env): Record<string, string>
```

The allowlisted environment a child gets. Pi's own update check is off.

**`createBrowserStream`** · `genai-host/src/tools/browserStream.ts:106-275` · function · ×1 files · ×1 uses

```ts
export function createBrowserStream(sessions: BrowserStreamSessions, { quietMs = DEFAULT_QUIET_MS } = {}): BrowserStream
```

**`endSessionTerminals`** · `genai-host/src/tools/process.ts:125-127` · function · ×1 files · ×1 uses

```ts
export async function endSessionTerminals(session: SessionId): Promise<void>
```

`ProcessTools.endSession` of the production `terminal` tool.

**`endTerminals`** · `genai-host/src/tools/process.ts:130-132` · function · ×1 files · ×1 uses

```ts
export async function endTerminals(tmuxSocketPath = DEFAULT_OPTIONS.tmuxSocketPath): Promise<void>
```

End the tmux server at `tmuxSocketPath` and every process in it; no server running is fine.

**`reportLostNotes`** · `genai-host/src/tools/zettelkasten.ts:70-72` · function · ×1 files · ×1 uses

```ts
export async function reportLostNotes(): Promise<void>
```

`ZettelkastenTools.reportLostNotes` of the production tools; call it once the tool server runs.

**`runningTerminal`** · `genai-host/src/tools/process.ts:142-149` · function · ×1 files · ×1 uses

```ts
export async function runningTerminal(session: SessionId, socketPath = DEFAULT_OPTIONS.tmuxSocketPath): Promise<RunningTerminal | null>
```

Where the running processes of `session` can be attached to, null when none runs.

**`startToolHost`** · `genai-host/src/tools/host.ts:110-201` · function · ×1 files · ×1 uses

```ts
export async function startToolHost({
  engine,
  backendToken,
  backendUrl,
  factories = TOOL_FACTORIES,
  port = Number(process.env.GIGACHAD_TOOLS_PORT || addresses.development.tools.port),
  statePath = TOOL_SERVER_STATE_PATH,
  fixedToken = process.env.GIGACHAD_TOOLS_TOKEN,
  rolesDirectory = ROLES_DIRECTORY,
  browsers,
  terminals,
  hasUserScope = canUseUserScope(),
}: ToolHostOptions): Promise<ToolHost>
```

**`threadPath`** · `genai-host/src/tools/backend.ts:81-83` · function · ×1 files · ×2 uses

```ts
export function threadPath(threadId: string, route: string): string
```

The path of a thread's `route`, e.g. `workspace/review`.

**`toolsStateDir`** · `genai-host/src/tools/process.ts:79` · constant · ×1 files · ×1 uses

```ts
export const toolsStateDir
```

The tool server's state (`terminal/`, `tool-server.json`): one per genai-host, so production sets its own.
