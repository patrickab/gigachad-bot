# `genai-host/src/tools/host.ts`

Starts the MCP tool server that gives agent threads gigachad's own tools, and connects the tools to engine and backend.

One server runs for genai-host's lifetime and serves every registered tool. Threads reach it with a token bound to their session and role; a Pi in a terminal uses one fixed token. The host answers what the tools need from the engine connection and the backend.

Consumes:
- The engine bridge's existing connection
- The backend's internal routes through `backend.ts`
- GIGACHAD_TOOLS_PORT, GIGACHAD_TOOLS_TOKEN and optional roles/<role>.secrets files

Provides:
- The running server, on which the engine bridge issues each thread's tool grant
- The path of the bound-token file
- UI-only parts, status lines and notices of tools are published to the backend, repeated while it refuses the connection

Invariants:
- UI-only parts, status lines and notices for a session the backend does not know (404) are dropped
- A role with a secrets file may use only the names listed there; `supervisor` may use all
- A session's publishes are sent one at a time in order

State:
- Bound tokens in $GIGACHAD_TOOLS_STATE_DIR/tool-server.json
- Publishes waiting for the backend, in memory per session

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`deploy/addresses.json`](../../../deploy/addresses.json.md)
- [`genai-host/src/engine/roleDefinition.ts`](../engine/roleDefinition.ts.md)
- [`genai-host/src/json.ts`](../json.ts.md)
- [`genai-host/src/tools/backend.ts`](backend.ts.md)
- [`genai-host/src/tools/deps.ts`](deps.ts.md)
- [`genai-host/src/tools/index.ts`](index.ts.md)
- [`genai-host/src/tools/process.ts`](process.ts.md)

## Imported by

- [`genai-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TOOL_SERVER_STATE_PATH`](#interface-TOOL_SERVER_STATE_PATH) | constant | ×1 | ×1 | The bound-token state file `startToolHost` uses by default. | `genai-host/src/tools/host.ts:41` |
| [`ToolHost`](#interface-ToolHost) | type | ×1 | ×2 |  | `genai-host/src/tools/host.ts:69-76` |
| [`startToolHost`](#interface-startToolHost) | function | ×1 | ×1 |  | `genai-host/src/tools/host.ts:78-157` |
| [`TOOL_SERVER_NAME`](#interface-TOOL_SERVER_NAME) | constant | ×0 | ×0 |  | `genai-host/src/tools/host.ts:39` |
| [`ToolHostOptions`](#interface-ToolHostOptions) | type | ×0 | ×0 |  | `genai-host/src/tools/host.ts:54-67` |

<a id="interface-TOOL_SERVER_STATE_PATH"></a>

**`TOOL_SERVER_STATE_PATH`** · `genai-host/src/tools/host.ts:41` · constant · ×1 files · ×1 uses

```ts
export const TOOL_SERVER_STATE_PATH
```

The bound-token state file `startToolHost` uses by default.

<a id="interface-ToolHost"></a>

**`ToolHost`** · `genai-host/src/tools/host.ts:69-76` · type · ×1 files · ×2 uses

```ts
export type ToolHost
```

<a id="interface-startToolHost"></a>

**`startToolHost`** · `genai-host/src/tools/host.ts:78-157` · function · ×1 files · ×1 uses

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
}: ToolHostOptions): Promise<ToolHost>
```

<a id="interface-TOOL_SERVER_NAME"></a>

**`TOOL_SERVER_NAME`** · `genai-host/src/tools/host.ts:39` · constant · ×0 files · ×0 uses

```ts
export const TOOL_SERVER_NAME
```

<a id="interface-ToolHostOptions"></a>

**`ToolHostOptions`** · `genai-host/src/tools/host.ts:54-67` · type · ×0 files · ×0 uses

```ts
export type ToolHostOptions
```
