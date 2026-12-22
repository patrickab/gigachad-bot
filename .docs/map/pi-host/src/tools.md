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
| [`host.ts`](tools/host.ts.md)                       | pi-host's tool server: one harness-bridge kit server named `gigachad` for pi-host's lifetime, serving the tools of… |
| [`index.ts`](tools/index.ts.md)                     | The registry of gigachad's tool modules (contract gigachad-tool-server): every `ToolFactory` listed here serves its… |
| [`intercom.ts`](tools/intercom.ts.md)               | The `intercom` tool of gigachad's MCP tool server (contract gigachad-tool-server): sessions of any harness message each… |
| [`memory.ts`](tools/memory.ts.md)                   | The `memory_tree`, `memory_read`, `memory_remember` and `memory_edit` tools of gigachad's MCP tool server (contracts… |
| [`process.ts`](tools/process.ts.md)                 | The `terminal` tool of gigachad's MCP tool server (contract gigachad-tool-server): long-running and interactive… |
| [`secrets.ts`](tools/secrets.ts.md)                 | The `request_secret` and `list_secrets` tools of gigachad's MCP tool server (contract gigachad-tool-server), over… |
| [`web.ts`](tools/web.ts.md)                         | The `web_search` and `web_fetch` tools of gigachad's MCP tool server (contract gigachad-tool-server), ported from the… |

## Imports from

- [`pi-host/src/`](../src.md)
- [`pi-host/src/engine/`](engine.md)

## Imported by

- [`pi-host/src/`](../src.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`BROWSER_STREAM_PATH`](tools/browserStream.ts.md#interface-BROWSER_STREAM_PATH) | constant | ×1 | ×1 |  | `pi-host/src/tools/browserStream.ts:19` |
| [`BrowserStreamSessions`](tools/browserStream.ts.md#interface-BrowserStreamSessions) | type | ×1 | ×1 | The part of contract session-browser's `BrowserSessions` the stream route uses. | `pi-host/src/tools/browserStream.ts:25-33` |
| [`BrowserStreamSocketData`](tools/browserStream.ts.md#interface-BrowserStreamSocketData) | type | ×1 | ×2 | The data of one browser stream socket; its id is the control holder id it takes control with. | `pi-host/src/tools/browserStream.ts:36-46` |
| [`ToolHost`](tools/host.ts.md#interface-ToolHost) | type | ×1 | ×2 |  | `pi-host/src/tools/host.ts:56-61` |
| [`browserSessions`](tools/browserSessions.ts.md#interface-browserSessions) | constant | ×1 | ×2 | Production instance, lazy: starts nothing until first used. | `pi-host/src/tools/browserSessions.ts:85-88` |
| [`childEnv`](tools/childEnv.ts.md#interface-childEnv) | function | ×1 | ×1 | The allowlisted environment a child gets. Pi's own update check is off. | `pi-host/src/tools/childEnv.ts:40-49` |
| [`createBrowserStream`](tools/browserStream.ts.md#interface-createBrowserStream) | function | ×1 | ×1 |  | `pi-host/src/tools/browserStream.ts:82-190` |
| [`startToolHost`](tools/host.ts.md#interface-startToolHost) | function | ×1 | ×1 |  | `pi-host/src/tools/host.ts:63-109` |

**`BROWSER_STREAM_PATH`** · `pi-host/src/tools/browserStream.ts:19` · constant · ×1 files · ×1 uses

```ts
export const BROWSER_STREAM_PATH
```

**`BrowserStreamSessions`** · `pi-host/src/tools/browserStream.ts:25-33` · type · ×1 files · ×1 uses

```ts
export type BrowserStreamSessions
```

The part of contract session-browser's `BrowserSessions` the stream route uses.

**`BrowserStreamSocketData`** · `pi-host/src/tools/browserStream.ts:36-46` · type · ×1 files · ×2 uses

```ts
export type BrowserStreamSocketData
```

The data of one browser stream socket; its id is the control holder id it takes control with.

**`ToolHost`** · `pi-host/src/tools/host.ts:56-61` · type · ×1 files · ×2 uses

```ts
export type ToolHost
```

**`browserSessions`** · `pi-host/src/tools/browserSessions.ts:85-88` · constant · ×1 files · ×2 uses

```ts
export const browserSessions: AgentBrowser
```

Production instance, lazy: starts nothing until first used.

**`childEnv`** · `pi-host/src/tools/childEnv.ts:40-49` · function · ×1 files · ×1 uses

```ts
export function childEnv(extraNames: string[], env: NodeJS.ProcessEnv = process.env): Record<string, string>
```

The allowlisted environment a child gets. Pi's own update check is off.

**`createBrowserStream`** · `pi-host/src/tools/browserStream.ts:82-190` · function · ×1 files · ×1 uses

```ts
export function createBrowserStream(sessions: BrowserStreamSessions): BrowserStream
```

**`startToolHost`** · `pi-host/src/tools/host.ts:63-109` · function · ×1 files · ×1 uses

```ts
export async function startToolHost({
  engine,
  backendToken,
  backendUrl,
  factories = TOOL_FACTORIES,
  port = Number(process.env.GIGACHAD_TOOLS_PORT || DEFAULT_TOOLS_PORT),
  statePath = `${toolsStateDir}/tool-server.json`,
  fixedToken = process.env.GIGACHAD_TOOLS_TOKEN,
  rolesDirectory = ROLES_DIRECTORY,
}: ToolHostOptions): Promise<ToolHost>
```
