# `genai-host/src/tools/host.ts`

Starts the MCP tool server that gives agent threads gigachad's own tools, and connects the tools to engine and backend.

One server runs for genai-host's lifetime and serves every registered tool. Threads reach it with a token bound to their session and role; a Pi in a terminal uses one fixed token. The host answers what the tools need from the engine connection and the backend, decides which secrets a role may use, and carries what tools show in a thread over a restart of the backend.

Consumes:
- The engine bridge's existing connection; it opens no second one
- The backend's internal routes for secrets, thread items, widgets, plugins and workspaces
- GIGACHAD_TOOLS_PORT (default 8320) and GIGACHAD_TOOLS_TOKEN, the terminal Pi's token
- Optional files roles/<role>.secrets with one allowed secret name per line

Provides:
- The running server, on which the engine bridge issues each thread's tool grant
- The path of the token file, from which the bridge learns role and tools of a thread without a backend record
- The route by which the backend hands over secrets answered by value
- Status lines, notices, UI-only parts and widgets refused at the connection are repeated each second for a minute, then given up and logged; the publishing tool goes on after the first refusal

Invariants:
- A text passed as a secret handle that matches no request of the thread stays out of the error message, since a model may pass a value there; a text that looks like a name, and the handle of an unusable request, are repeated in it
- UI-only parts, status lines and notices for a session the backend does not know (404) are dropped, not reported as errors
- A role with a secrets file may use only the names listed there
- A session's publishes are sent one at a time in order, because the backend keeps whatever arrives last
- A status line still waiting is dropped once a newer one of the same session and key is published

State:
- Tokens bound to threads in $GIGACHAD_TOOLS_STATE_DIR/tool-server.json, so threads keep their tools across restarts
- Publishes waiting for the backend, in memory per session: closing the host loses and logs them

Facts:
- A role without a secrets file may use every allow-listed secret, and so may the role `supervisor`
- The fixed terminal token has the role `supervisor` and every tool
- A secret is taken for a name when it is upper-case letters, digits and underscores, otherwise for a request handle
- Waking and status lines throw until the server has started, because tool factories run before it
- Saving a widget is not silently dropped for an unknown session: the tool gets the error, unless the save was already being repeated, then it is logged
- Only a refused connection is repeated; a publish cut off after it connected is not, since the backend may have taken it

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
| [`TOOL_SERVER_STATE_PATH`](#interface-TOOL_SERVER_STATE_PATH) | constant | ×1 | ×1 | The bound-token state file `startToolHost` uses by default. | `genai-host/src/tools/host.ts:38` |
| [`ToolHost`](#interface-ToolHost) | type | ×1 | ×2 |  | `genai-host/src/tools/host.ts:63-70` |
| [`startToolHost`](#interface-startToolHost) | function | ×1 | ×1 |  | `genai-host/src/tools/host.ts:72-145` |
| [`TOOL_SERVER_NAME`](#interface-TOOL_SERVER_NAME) | constant | ×0 | ×0 |  | `genai-host/src/tools/host.ts:36` |
| [`ToolHostOptions`](#interface-ToolHostOptions) | type | ×0 | ×0 |  | `genai-host/src/tools/host.ts:48-61` |

<a id="interface-TOOL_SERVER_STATE_PATH"></a>

**`TOOL_SERVER_STATE_PATH`** · `genai-host/src/tools/host.ts:38` · constant · ×1 files · ×1 uses

```ts
export const TOOL_SERVER_STATE_PATH
```

The bound-token state file `startToolHost` uses by default.

<a id="interface-ToolHost"></a>

**`ToolHost`** · `genai-host/src/tools/host.ts:63-70` · type · ×1 files · ×2 uses

```ts
export type ToolHost
```

<a id="interface-startToolHost"></a>

**`startToolHost`** · `genai-host/src/tools/host.ts:72-145` · function · ×1 files · ×1 uses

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

**`TOOL_SERVER_NAME`** · `genai-host/src/tools/host.ts:36` · constant · ×0 files · ×0 uses

```ts
export const TOOL_SERVER_NAME
```

<a id="interface-ToolHostOptions"></a>

**`ToolHostOptions`** · `genai-host/src/tools/host.ts:48-61` · type · ×0 files · ×0 uses

```ts
export type ToolHostOptions
```
