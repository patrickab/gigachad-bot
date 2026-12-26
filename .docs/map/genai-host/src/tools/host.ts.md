# `genai-host/src/tools/host.ts`

Starts the MCP tool server that gives agent threads gigachad's own tools, and ends the sessions' browsers and terminals.

One server runs for genai-host's lifetime and serves every registered tool. Threads reach it with a token bound to their session and role; a Pi in a terminal uses one fixed token. The host answers what the tools need from the engine connection and the backend, owns the life of the browsers and terminal processes the tools start, and keeps the message pool of the sessions open.

Consumes:
- The engine bridge's existing connection
- The backend's internal routes through `backend.ts`
- GIGACHAD_TOOLS_PORT, GIGACHAD_TOOLS_TOKEN and optional roles/<role>.secrets files
- The browsers and terminals it may end, named by its caller

Provides:
- The running server, on which the engine bridge issues each thread's tool grant
- UI-only parts, status lines and notices of tools are published to the backend, repeated while it refuses the connection
- Idle browsers released, looked for once a minute until the host closes
- The end of a deleted session's browser and terminals, in the background; a failure of either is only logged
- The `intercom` tool beside those of the given factories; a deleted session's undelivered messages are looked at at once

Invariants:
- Status lines and notices for a session the backend does not know (404) are dropped, and UI-only parts too unless the tool requires a thread
- A role with a secrets file may use only the names listed there; `supervisor` may use all
- A session's publishes are sent one at a time in order
- Browsers and terminals have no default: a test's host with the real ones would end those of the running app
- Nothing is awaited between the server's start and the return: the server delivers stored messages at once, and its caller first has to set up what a turn needs
- The start fails when the intercom's state cannot be opened, also while another genai-host holds the same directory

State:
- Bound tokens in $GIGACHAD_TOOLS_STATE_DIR/tool-server.json; the intercom's messages and callers in the same directory
- Publishes waiting for the backend, in memory per session

Facts:
- Closing leaves browsers and terminals running in their systemd scopes; where no scope can be had (a preview) it ends them first, waiting at most 3 seconds, because a preview is killed 5 seconds after its SIGTERM

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`deploy/addresses.json`](../../../deploy/addresses.json.md)
- [`genai-host/src/engine/roleDefinition.ts`](../engine/roleDefinition.ts.md)
- [`genai-host/src/gateway/cheapModel.ts`](../gateway/cheapModel.ts.md)
- [`genai-host/src/json.ts`](../json.ts.md)
- [`genai-host/src/tools/backend.ts`](backend.ts.md)
- [`genai-host/src/tools/browserSessions.ts`](browserSessions.ts.md)
- [`genai-host/src/tools/chatTools.ts`](chatTools.ts.md)
- [`genai-host/src/tools/childEnv.ts`](childEnv.ts.md)
- [`genai-host/src/tools/deps.ts`](deps.ts.md)
- [`genai-host/src/tools/index.ts`](index.ts.md)
- [`genai-host/src/tools/intercom.ts`](intercom.ts.md)
- [`genai-host/src/tools/process.ts`](process.ts.md)

## Imported by

- [`genai-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TOOL_SERVER_STATE_PATH`](#interface-TOOL_SERVER_STATE_PATH) | constant | ×1 | ×1 | The bound-token state file `startToolHost` uses by default. | `genai-host/src/tools/host.ts:54` |
| [`ToolHost`](#interface-ToolHost) | type | ×1 | ×2 |  | `genai-host/src/tools/host.ts:101-108` |
| [`startToolHost`](#interface-startToolHost) | function | ×1 | ×1 |  | `genai-host/src/tools/host.ts:110-201` |
| [`TOOL_SERVER_NAME`](#interface-TOOL_SERVER_NAME) | constant | ×0 | ×0 |  | `genai-host/src/tools/host.ts:52` |
| [`Terminals`](#interface-Terminals) | type | ×0 | ×0 | Ends the processes of the `terminal` tool. | `genai-host/src/tools/host.ts:75-78` |
| [`ToolHostOptions`](#interface-ToolHostOptions) | type | ×0 | ×0 |  | `genai-host/src/tools/host.ts:80-99` |

<a id="interface-TOOL_SERVER_STATE_PATH"></a>

**`TOOL_SERVER_STATE_PATH`** · `genai-host/src/tools/host.ts:54` · constant · ×1 files · ×1 uses

```ts
export const TOOL_SERVER_STATE_PATH
```

The bound-token state file `startToolHost` uses by default.

<a id="interface-ToolHost"></a>

**`ToolHost`** · `genai-host/src/tools/host.ts:101-108` · type · ×1 files · ×2 uses

```ts
export type ToolHost
```

<a id="interface-startToolHost"></a>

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

<a id="interface-TOOL_SERVER_NAME"></a>

**`TOOL_SERVER_NAME`** · `genai-host/src/tools/host.ts:52` · constant · ×0 files · ×0 uses

```ts
export const TOOL_SERVER_NAME
```

<a id="interface-Terminals"></a>

**`Terminals`** · `genai-host/src/tools/host.ts:75-78` · type · ×0 files · ×0 uses

```ts
export type Terminals
```

Ends the processes of the `terminal` tool.

<a id="interface-ToolHostOptions"></a>

**`ToolHostOptions`** · `genai-host/src/tools/host.ts:80-99` · type · ×0 files · ×0 uses

```ts
export type ToolHostOptions
```
