# `pi-host/src/tools`

?

## Parent

- [`pi-host/src/`](../src.md)

## Contents

| Name                                                | Description |
| --------------------------------------------------- | --- |
| [`backend.ts`](tools/backend.ts.md)                 | pi-host's side of the backend's secrets, UI-only parts and tool-server thread items (contract gigachad-tool-server,… |
| [`browser.ts`](tools/browser.ts.md)                 | The `browser` tool of gigachad's MCP tool server (contract session-browser): the model drives its thread's own Chrome… |
| [`browserSessions.ts`](tools/browserSessions.ts.md) | The adapter to agent-browser (contract session-browser): one headless Chrome per agent thread, driven by the `browser`… |
| [`browserStream.ts`](tools/browserStream.ts.md)     | Browser stream route `WS /browser/stream?session=&lt;SessionId>` (contract session-browser, "pi-host stream route"). |
| [`childEnv.ts`](tools/childEnv.ts.md)               | The environment a tool process or pi-host's `pi --version` inherits: an allowlist over pi-host's own environment. |
| [`deps.ts`](tools/deps.ts.md)                       | The seam of gigachad's MCP tool server (contract gigachad-tool-server, "Seam types"): what every tool module… |
| [`host.ts`](tools/host.ts.md)                       | Starts pi-host's gigachad MCP tool server with its tools, persistent token state and secret handling. |
| [`index.ts`](tools/index.ts.md)                     | Registry of the tool factories served by gigachad's MCP tool server; a role may list only tools from these. |
| [`intercom.ts`](tools/intercom.ts.md)               | The `intercom` tool of gigachad's MCP tool server (contract gigachad-tool-server): sessions of any harness message each… |
| [`memory.ts`](tools/memory.ts.md)                   | The user-memory MCP tools (tree, read, remember, edit) as a thin adapter over memory-store. |
| [`plugins.ts`](tools/plugins.ts.md)                 | The `plugin_list` and `plugin_call` tools of gigachad's MCP tool server: an agent runs the same actions as the pages of… |
| [`preview.ts`](tools/preview.ts.md)                 | The `show_preview` tool of gigachad's MCP tool server: a file of the thread's working directory in the user's file… |
| [`process.ts`](tools/process.ts.md)                 | The `terminal` tool of gigachad's MCP tool server (contract gigachad-tool-server): long-running and interactive… |
| [`secrets.ts`](tools/secrets.ts.md)                 | The request_secret and list_secrets MCP tools; neither ever returns a secret value. |
| [`web.ts`](tools/web.ts.md)                         | The web_search and web_fetch MCP tools, ported from pi-web-access, configured by the owner's web-search.json. |
| [`widget.ts`](tools/widget.ts.md)                   | The `show_widget` tool of gigachad's MCP tool server: an HTML page the agent shows the user in the thread's file panel. |
| [`workspace.ts`](tools/workspace.ts.md)             | The `review_fix_merge` and `merge_now` tools of gigachad's MCP tool server: the agent of an interactive thread has its… |

## Imports from

- [`pi-host/src/`](../src.md)
- [`pi-host/src/engine/`](engine.md)

## Imported by

- [`pi-host/src/`](../src.md)
- [`pi-host/src/engine/`](engine.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BROWSER_STREAM_PATH`](tools/browserStream.ts.md#interface-BROWSER_STREAM_PATH) | constant | ×1 | ×1 |  | `pi-host/src/tools/browserStream.ts:23` |
| [`BrowserStreamSessions`](tools/browserStream.ts.md#interface-BrowserStreamSessions) | type | ×1 | ×1 | The part of contract session-browser's `BrowserSessions` the stream route uses. | `pi-host/src/tools/browserStream.ts:29-39` |
| [`BrowserStreamSocketData`](tools/browserStream.ts.md#interface-BrowserStreamSocketData) | type | ×1 | ×2 | The data of one browser stream socket; its id is the control holder id it takes control with. | `pi-host/src/tools/browserStream.ts:42-56` |
| [`PLUGIN_TOOLS`](tools/plugins.ts.md#interface-PLUGIN_TOOLS) | constant | ×1 | ×2 |  | `pi-host/src/tools/plugins.ts:11` |
| [`TOOL_SERVER_STATE_PATH`](tools/host.ts.md#interface-TOOL_SERVER_STATE_PATH) | constant | ×1 | ×1 | The bound-token state file `startToolHost` uses by default. | `pi-host/src/tools/host.ts:37` |
| [`ToolHost`](tools/host.ts.md#interface-ToolHost) | type | ×1 | ×2 |  | `pi-host/src/tools/host.ts:63-70` |
| [`browserSessions`](tools/browserSessions.ts.md#interface-browserSessions) | constant | ×1 | ×3 | Production instance, lazy: starts nothing until first used. | `pi-host/src/tools/browserSessions.ts:106-109` |
| [`childEnv`](tools/childEnv.ts.md#interface-childEnv) | function | ×1 | ×1 | The allowlisted environment a child gets. Pi's own update check is off. | `pi-host/src/tools/childEnv.ts:40-49` |
| [`createBackendClient`](tools/backend.ts.md#interface-createBackendClient) | function | ×1 | ×1 |  | `pi-host/src/tools/backend.ts:66-144` |
| [`createBrowserStream`](tools/browserStream.ts.md#interface-createBrowserStream) | function | ×1 | ×1 |  | `pi-host/src/tools/browserStream.ts:92-223` |
| [`startToolHost`](tools/host.ts.md#interface-startToolHost) | function | ×1 | ×1 |  | `pi-host/src/tools/host.ts:72-137` |

**`BROWSER_STREAM_PATH`** · `pi-host/src/tools/browserStream.ts:23` · constant · ×1 files · ×1 uses

```ts
export const BROWSER_STREAM_PATH
```

**`BrowserStreamSessions`** · `pi-host/src/tools/browserStream.ts:29-39` · type · ×1 files · ×1 uses

```ts
export type BrowserStreamSessions
```

The part of contract session-browser's `BrowserSessions` the stream route uses.

**`BrowserStreamSocketData`** · `pi-host/src/tools/browserStream.ts:42-56` · type · ×1 files · ×2 uses

```ts
export type BrowserStreamSocketData
```

The data of one browser stream socket; its id is the control holder id it takes control with.

**`PLUGIN_TOOLS`** · `pi-host/src/tools/plugins.ts:11` · constant · ×1 files · ×2 uses

```ts
export const PLUGIN_TOOLS: readonly string[]
```

**`TOOL_SERVER_STATE_PATH`** · `pi-host/src/tools/host.ts:37` · constant · ×1 files · ×1 uses

```ts
export const TOOL_SERVER_STATE_PATH
```

The bound-token state file `startToolHost` uses by default.

**`ToolHost`** · `pi-host/src/tools/host.ts:63-70` · type · ×1 files · ×2 uses

```ts
export type ToolHost
```

**`browserSessions`** · `pi-host/src/tools/browserSessions.ts:106-109` · constant · ×1 files · ×3 uses

```ts
export const browserSessions: AgentBrowser
```

Production instance, lazy: starts nothing until first used.

**`childEnv`** · `pi-host/src/tools/childEnv.ts:40-49` · function · ×1 files · ×1 uses

```ts
export function childEnv(extraNames: string[], env: NodeJS.ProcessEnv = process.env): Record<string, string>
```

The allowlisted environment a child gets. Pi's own update check is off.

**`createBackendClient`** · `pi-host/src/tools/backend.ts:66-144` · function · ×1 files · ×1 uses

```ts
export function createBackendClient(token: string, baseUrl: string = BACKEND_URL): BackendClient
```

**`createBrowserStream`** · `pi-host/src/tools/browserStream.ts:92-223` · function · ×1 files · ×1 uses

```ts
export function createBrowserStream(sessions: BrowserStreamSessions, { quietMs = DEFAULT_QUIET_MS } = {}): BrowserStream
```

**`startToolHost`** · `pi-host/src/tools/host.ts:72-137` · function · ×1 files · ×1 uses

```ts
export async function startToolHost({
  engine,
  backendToken,
  backendUrl,
  factories = TOOL_FACTORIES,
  port = Number(process.env.GIGACHAD_TOOLS_PORT || DEFAULT_TOOLS_PORT),
  statePath = TOOL_SERVER_STATE_PATH,
  fixedToken = process.env.GIGACHAD_TOOLS_TOKEN,
  rolesDirectory = ROLES_DIRECTORY,
}: ToolHostOptions): Promise<ToolHost>
```
