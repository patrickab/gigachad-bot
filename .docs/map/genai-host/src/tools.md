# `genai-host/src/tools`

The tools gigachad gives its agents (browser, terminal, web search, notes, memory and more) and the server for them.

Agent threads, and a Pi running in a terminal, get the app's own abilities from here over MCP, the protocol by which agents call external tools; chat completions, which have no agent thread, get a few of them. The directory also serves the live picture of an agent's browser to the user, who can take over control.

At start, `host.ts` launches one tool server with the tool modules listed in `index.ts`, and adds two of its own: the `intercom`, through which sessions message each other, and `spawn_subagent`, which hands one task to a hidden session on the thread's folder. Longer work goes to child sessions with worktrees of their own, which the Python backend runs. A thread reaches the server with a token bound to its session and role, a terminal Pi with one fixed token that leaves out the tools marked for app threads only, and a chat's call passes through `chatTools.ts`. Modules are written against the dependencies in `deps.ts`, which the host fulfils through the engine connection and the backend, and register what outlives a call with its lifecycle hooks: started, session deleted and close. Close hooks run before anything a tool uses closes, and are waited for 3 seconds at most. A deleted session's subagents are removed, an archived one's cancelled. Some results are shown to the user as a part named after the tool (`show_plot`, `show_widget`, `show_preview`), which the backend and frontend find by that name.

Much of the work survives a restart or a failure through files. A terminal process's exit is reported again, also after a restart, until it reached the agent or was given up; how far its log was searched for `notify` is kept in `<name>.notify-offset`, and a run counts as lost only when tmux answered that its window is gone. A `<name>.deleted` file under the browser profile root marks a deleted thread's browser still to be removed. A note under way when genai-host stops is finished at the next start; an entry left by an older genai-host without a role is reported as lost instead. Subagents and their reports are stored in the tools' state folder and followed on after a restart. Secrets the user typed in are held in memory and are lost with it. Browsers and terminals outlive genai-host where it can use systemd user scopes and are ended at its shutdown elsewhere.

## Boundaries

- The server opens no second engine connection: it uses the one the host is given (genai-host/src/tools/host.ts)
- An agent asking for a secret gets only a handle or a name, never the value, and one using a passkey never gets its key; tool modules reach secrets through the secret store, not through backend requests (genai-host/src/tools/host.ts, passkeys.ts)
- Processes started for agents get an allow-listed environment, never a copy of genai-host's own: terminal commands what harness-bridge hands on to agents' shells without genai-host's own settings, browsers a narrower list (genai-host/src/tools/childEnv.ts)
- A tool every chat may use must not reach the host's own services or data, so a chat's page fetch reaches public addresses only (genai-host/src/tools/chatTools.ts)
- A subagent gets none of gigachad's own tools (genai-host/src/tools/host.ts)
- genai-host imports no agent factory code: the limits of agent browsers it shares with the factory live in the machine-settings package
- Factory agents have the factory's tool server, not this one

## Where to change

- Add a new agent tool, also one that calls a new backend route: `genai-host/src/tools/index.ts`
- Offer a tool to chats, or change what a chat without host access gets: `genai-host/src/tools/chatTools.ts`
- Give tools something new from the engine: `genai-host/src/tools/deps.ts`, `genai-host/src/tools/host.ts`
- Change which secrets a role may use: `genai-host/src/tools/host.ts`
- Let agents' browsers see another environment variable, or keep one of genai-host's settings from their terminals: `genai-host/src/tools/childEnv.ts`
- Change how long an agent's browser stays open: `genai-host/src/tools/browserSessions.ts`

## Parent

- [`genai-host/src/`](../src.md)

## Contents

| Name                                                          | Description |
| ------------------------------------------------------------- | --- |
| [`backend.ts`](tools/backend.ts.md)                           | The one authenticated request function by which genai-host calls the Python backend, and the store of typed-in secrets. |
| [`browser.ts`](tools/browser.ts.md)                           | The agent tool that drives a thread's own Chrome browser: navigate, click, read pages and take screenshots. |
| [`browserSessions.ts`](tools/browserSessions.ts.md)           | Runs one headless Chrome per agent thread through agent-browser: start, control hand-over, idle release, clean-up. |
| [`browserStream.ts`](tools/browserStream.ts.md)               | WebSocket route that streams a thread's browser live to the user's Browser panel and passes the user's input back. |
| [`chatTools.ts`](tools/chatTools.ts.md)                       | Lets chat completions call a small set of the app's agent tools without an agent thread. |
| [`childEnv.ts`](tools/childEnv.ts.md)                         | Decides what processes started by genai-host inherit: an environment without secrets, and a systemd scope of their own. |
| [`childSessions.ts`](tools/childSessions.ts.md)               | The tools with which a session starts child sessions, messages and lists them; the backend runs them and wakes the… |
| [`deps.ts`](tools/deps.ts.md)                                 | Defines what every agent tool gets from genai-host: sessions, waking, publishing, secrets and calls to the backend. |
| [`edits.ts`](tools/edits.ts.md)                               | Applies an agent's exact text replacements to a text it wrote earlier, so it need not send the whole text again. |
| [`findings.ts`](tools/findings.ts.md)                         | The agent tool by which a thread's agent reports a problem it noticed, stored with the repository's findings. |
| [`host.ts`](tools/host.ts.md)                                 | Starts the MCP tool server that gives agent threads gigachad's own tools, and runs the tools' lifecycle hooks. |
| [`htmlToMarkdown.ts`](tools/htmlToMarkdown.ts.md)             | Worker thread that turns the HTML page it is started with into Markdown of the page's readable content. Posts the… |
| [`index.ts`](tools/index.ts.md)                               | The list of the agent tool modules genai-host's tool server offers, all but the `intercom` tool. |
| [`intercom.ts`](tools/intercom.ts.md)                         | Decides which agent sessions can message each other through the `intercom` tool, and opens the store of their messages. |
| [`memory.ts`](tools/memory.ts.md)                             | The agent tools for the user's long-term memory: browse, read, remember and edit topics. |
| [`passkeyAuthenticator.ts`](tools/passkeyAuthenticator.ts.md) | Signs in or registers with a passkey in a running Chrome: a virtual authenticator exists only while one button of the… |
| [`passkeys.ts`](tools/passkeys.ts.md)                         | The `use_passkey` and `create_passkey` tools: the user approves, the thread's browser signs, the agent never gets a key. |
| [`plot.ts`](tools/plot.ts.md)                                 | The agent tool that draws an interactive Plotly figure, as numbered drafts first, then shown to the user. |
| [`plugins.ts`](tools/plugins.ts.md)                           | The agent tools that list a project's plugins and run their actions, the same ones the plugin pages use. |
| [`preview.ts`](tools/preview.ts.md)                           | The agent tool that opens a file of the thread's working directory in the user's file panel. |
| [`process.ts`](tools/process.ts.md)                           | The agent tool for long-running and interactive terminal processes in tmux, telling the agent when one ends. |
| [`publicFetch.ts`](tools/publicFetch.ts.md)                   | Fetches a URL from public internet addresses only, so a caller cannot reach this machine or its networks through it. |
| [`runners.ts`](tools/runners.ts.md)                           | The agent tools that reserve a place for a job on one of the user's machines and tell the agent how to run it there. |
| [`schedule.ts`](tools/schedule.ts.md)                         | The agent tools that create, list and delete the user's scheduled tasks, which the backend keeps and runs. |
| [`secrets.ts`](tools/secrets.ts.md)                           | The agent tools that ask the user for a secret and list the secret names a role may use, never showing values. |
| [`subagents.ts`](tools/subagents.ts.md)                       | The `spawn_subagent` tool of app threads: a hidden session on the thread's folder for one task, over harness-bridge's… |
| [`web.ts`](tools/web.ts.md)                                   | The agent tools for searching the web and reading a web page as Markdown. |
| [`widget.ts`](tools/widget.ts.md)                             | The agent tool that shows the user a small HTML page beside the chat, such as a chart or mock-up, and edits it. |
| [`workspace.ts`](tools/workspace.ts.md)                       | The agent tools that have a thread's work reviewed and merged, hold that merge, or ask for a worktree to edit in. |
| [`zettelkasten.ts`](tools/zettelkasten.ts.md)                 | The agent tools that search the user's notes (zettelkasten) and write new ones. |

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
| [`BackendRequest`](tools/backend.ts.md#interface-BackendRequest) | type | ×3 | ×3 | Calls `path` below `/api/internal/tools` and answers its JSON, unchecked against `Answer`, undefined for no content.… | `genai-host/src/tools/backend.ts:37-41` |
| [`BackendError`](tools/backend.ts.md#interface-BackendError) | class | ×2 | ×3 | A backend answer other than success; `detail` is the backend's text without the route. | `genai-host/src/tools/backend.ts:18-26` |
| [`createBackendRequest`](tools/backend.ts.md#interface-createBackendRequest) | function | ×2 | ×2 |  | `genai-host/src/tools/backend.ts:43-57` |
| [`BROWSER_STREAM_PATH`](tools/browserStream.ts.md#interface-BROWSER_STREAM_PATH) | constant | ×1 | ×1 |  | `genai-host/src/tools/browserStream.ts:10` |
| [`BrowserStreamSessions`](tools/browserStream.ts.md#interface-BrowserStreamSessions) | type | ×1 | ×1 |  | `genai-host/src/tools/browserStream.ts:12-25` |
| [`BrowserStreamSocketData`](tools/browserStream.ts.md#interface-BrowserStreamSocketData) | type | ×1 | ×2 |  | `genai-host/src/tools/browserStream.ts:27-46` |
| [`PLUGIN_TOOLS`](tools/plugins.ts.md#interface-PLUGIN_TOOLS) | constant | ×1 | ×2 | Two tools instead of one per action: a thread's tools are fixed by its grant | `genai-host/src/tools/plugins.ts:16` |
| [`SPAWN_SUBAGENT_TOOL_NAME`](tools/subagents.ts.md#interface-SPAWN_SUBAGENT_TOOL_NAME) | constant | ×1 | ×2 |  | `genai-host/src/tools/subagents.ts:15` |
| [`TOOL_FACTORIES`](tools/index.ts.md#interface-TOOL_FACTORIES) | constant | ×1 | ×1 |  | `genai-host/src/tools/index.ts:20` |
| [`TOOL_SERVER_STATE_PATH`](tools/host.ts.md#interface-TOOL_SERVER_STATE_PATH) | constant | ×1 | ×1 |  | `genai-host/src/tools/host.ts:23` |
| [`ToolHost`](tools/host.ts.md#interface-ToolHost) | type | ×1 | ×2 |  | `genai-host/src/tools/host.ts:59-70` |
| [`browserSessions`](tools/browserSessions.ts.md#interface-browserSessions) | constant | ×1 | ×1 | The running app's browsers. | `genai-host/src/tools/browserSessions.ts:113-117` |
| [`commandEnvironment`](tools/childEnv.ts.md#interface-commandEnvironment) | function | ×1 | ×1 | What a terminal process finds: the variables handed on to agents' shells, without genai-host's own settings. | `genai-host/src/tools/childEnv.ts:53-56` |
| [`createBrowserStream`](tools/browserStream.ts.md#interface-createBrowserStream) | function | ×1 | ×1 |  | `genai-host/src/tools/browserStream.ts:81-249` |
| [`runningTerminal`](tools/process.ts.md#interface-runningTerminal) | function | ×1 | ×1 | Where the running processes of `session` can be attached to, null when none runs. | `genai-host/src/tools/process.ts:123-130` |
| [`startToolHost`](tools/host.ts.md#interface-startToolHost) | function | ×1 | ×1 |  | `genai-host/src/tools/host.ts:72-175` |
| [`threadPath`](tools/backend.ts.md#interface-threadPath) | function | ×1 | ×2 |  | `genai-host/src/tools/backend.ts:68-70` |
| [`toolsStateDir`](tools/process.ts.md#interface-toolsStateDir) | constant | ×1 | ×1 |  | `genai-host/src/tools/process.ts:43` |

**`BackendRequest`** · `genai-host/src/tools/backend.ts:37-41` · type · ×3 files · ×3 uses

```ts
export type BackendRequest
```

Calls `path` below `/api/internal/tools` and answers its JSON, unchecked against `Answer`, undefined for no content.
Any status but success rejects with `BackendError`.

**`BackendError`** · `genai-host/src/tools/backend.ts:18-26` · class · ×2 files · ×3 uses

```ts
export class BackendError extends Error
```

A backend answer other than success; `detail` is the backend's text without the route.

**`createBackendRequest`** · `genai-host/src/tools/backend.ts:43-57` · function · ×2 files · ×2 uses

```ts
export function createBackendRequest(token: string, baseUrl: string = BACKEND_URL): BackendRequest
```

**`BROWSER_STREAM_PATH`** · `genai-host/src/tools/browserStream.ts:10` · constant · ×1 files · ×1 uses

```ts
export const BROWSER_STREAM_PATH
```

**`BrowserStreamSessions`** · `genai-host/src/tools/browserStream.ts:12-25` · type · ×1 files · ×1 uses

```ts
export type BrowserStreamSessions
```

**`BrowserStreamSocketData`** · `genai-host/src/tools/browserStream.ts:27-46` · type · ×1 files · ×2 uses

```ts
export type BrowserStreamSocketData
```

**`PLUGIN_TOOLS`** · `genai-host/src/tools/plugins.ts:16` · constant · ×1 files · ×2 uses

```ts
export const PLUGIN_TOOLS: readonly string[]
```

Two tools instead of one per action: a thread's tools are fixed by its grant

**`SPAWN_SUBAGENT_TOOL_NAME`** · `genai-host/src/tools/subagents.ts:15` · constant · ×1 files · ×2 uses

```ts
export const SPAWN_SUBAGENT_TOOL_NAME
```

**`TOOL_FACTORIES`** · `genai-host/src/tools/index.ts:20` · constant · ×1 files · ×1 uses

```ts
export const TOOL_FACTORIES: readonly ToolFactory[]
```

**`TOOL_SERVER_STATE_PATH`** · `genai-host/src/tools/host.ts:23` · constant · ×1 files · ×1 uses

```ts
export const TOOL_SERVER_STATE_PATH
```

**`ToolHost`** · `genai-host/src/tools/host.ts:59-70` · type · ×1 files · ×2 uses

```ts
export type ToolHost
```

**`browserSessions`** · `genai-host/src/tools/browserSessions.ts:113-117` · constant · ×1 files · ×1 uses

```ts
export const browserSessions: AgentBrowser
```

The running app's browsers.

**`commandEnvironment`** · `genai-host/src/tools/childEnv.ts:53-56` · function · ×1 files · ×1 uses

```ts
export function commandEnvironment(env: Environment = process.env): Environment
```

What a terminal process finds: the variables handed on to agents' shells, without genai-host's own settings.

**`createBrowserStream`** · `genai-host/src/tools/browserStream.ts:81-249` · function · ×1 files · ×1 uses

```ts
export function createBrowserStream(sessions: BrowserStreamSessions, { quietMs = DEFAULT_QUIET_MS } = {}): BrowserStream
```

**`runningTerminal`** · `genai-host/src/tools/process.ts:123-130` · function · ×1 files · ×1 uses

```ts
export async function runningTerminal(session: SessionId, socketPath = DEFAULT_OPTIONS.tmuxSocketPath): Promise<RunningTerminal | null>
```

Where the running processes of `session` can be attached to, null when none runs.

**`startToolHost`** · `genai-host/src/tools/host.ts:72-175` · function · ×1 files · ×1 uses

```ts
export async function startToolHost({
  engine,
  backendToken,
  backendUrl,
  factories,
  port = Number(process.env.GIGACHAD_TOOLS_PORT || addresses.development.tools.port),
  statePath = TOOL_SERVER_STATE_PATH,
  fixedToken = process.env.GIGACHAD_TOOLS_TOKEN,
  rolesDirectory = ROLES_DIRECTORY,
}: ToolHostOptions): Promise<ToolHost>
```

**`threadPath`** · `genai-host/src/tools/backend.ts:68-70` · function · ×1 files · ×2 uses

```ts
export function threadPath(threadId: string, route: string): string
```

**`toolsStateDir`** · `genai-host/src/tools/process.ts:43` · constant · ×1 files · ×1 uses

```ts
export const toolsStateDir
```
