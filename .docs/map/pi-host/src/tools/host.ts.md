# `pi-host/src/tools/host.ts`

Starts pi-host's gigachad MCP tool server with its tools, persistent token state and secret handling.

One ToolServer named gigachad for pi-host's lifetime on a fixed loopback port, so MCP urls in stored thread definitions stay valid across restarts. Bound tokens persist in tool-server.json; the engine bridge's turn-start refresh reads it to adopt a thread without backend record by its token's role and to learn its granted tools. It is also where a thread's secret allow-list is narrowed per role, and where tool modules' engine injections and self-published UI-only parts are wired to the engine connection and the backend.

Consumes:
- GIGACHAD_TOOLS_PORT (default 8320)
- GIGACHAD_TOOLS_STATE_DIR / pi-host state dir for tool-server.json
- GIGACHAD_TOOLS_TOKEN (fixed terminal-Pi token, role supervisor, every tool)
- backend internal routes (secret names, resolve, requests, ui parts, thread items)
- the engine bridge's lazy connection, including Engine.injectContext
- roles/<role>.secrets sidecars (none exist in the repo today)

Provides:
- startToolHost -> {server, statePath, handle (PUT /tools/secret-values/{id}), close}
- TOOL_SERVER_STATE_PATH, TOOL_SERVER_NAME
- ToolDeps.injectContext: Engine.injectContext with the engine's rejections passed on unchanged
- ToolDeps.publishUiPart: POST /threads/{id}/ui-parts with a fresh call id `<tool>-<uuid>` and no toolCallId; a backend 404 drops it

Invariants:
- The kit has no API to change a bound token's tools; a second token may be bound to the same session
- The kit's TokenStore reads the state file at start and rewrites it after every bind and revoke
- Secret restriction: roles/<role>.secrets read on every call; no sidecar or role supervisor = every allow-listed name

Facts:
- A thread's role is the backend's thread record (thread_configs); the token's role only seeds the record of a thread adopted without one

## Directory

- [`pi-host/src/tools/`](../tools.md)

## Imports

- [`pi-host/src/engine/roleDefinition.ts`](../engine/roleDefinition.ts.md)
- [`pi-host/src/json.ts`](../json.ts.md)
- [`pi-host/src/tools/backend.ts`](backend.ts.md)
- [`pi-host/src/tools/deps.ts`](deps.ts.md)
- [`pi-host/src/tools/index.ts`](index.ts.md)
- [`pi-host/src/tools/process.ts`](process.ts.md)

## Imported by

- [`pi-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TOOL_SERVER_STATE_PATH`](#interface-TOOL_SERVER_STATE_PATH) | constant | ×1 | ×1 | The bound-token state file `startToolHost` uses by default. | `pi-host/src/tools/host.ts:37` |
| [`ToolHost`](#interface-ToolHost) | type | ×1 | ×2 |  | `pi-host/src/tools/host.ts:63-70` |
| [`startToolHost`](#interface-startToolHost) | function | ×1 | ×1 |  | `pi-host/src/tools/host.ts:72-137` |
| [`TOOL_SERVER_NAME`](#interface-TOOL_SERVER_NAME) | constant | ×0 | ×0 |  | `pi-host/src/tools/host.ts:35` |
| [`ToolHostOptions`](#interface-ToolHostOptions) | type | ×0 | ×0 |  | `pi-host/src/tools/host.ts:48-61` |

<a id="interface-TOOL_SERVER_STATE_PATH"></a>

**`TOOL_SERVER_STATE_PATH`** · `pi-host/src/tools/host.ts:37` · constant · ×1 files · ×1 uses

```ts
export const TOOL_SERVER_STATE_PATH
```

The bound-token state file `startToolHost` uses by default.

<a id="interface-ToolHost"></a>

**`ToolHost`** · `pi-host/src/tools/host.ts:63-70` · type · ×1 files · ×2 uses

```ts
export type ToolHost
```

<a id="interface-startToolHost"></a>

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

<a id="interface-TOOL_SERVER_NAME"></a>

**`TOOL_SERVER_NAME`** · `pi-host/src/tools/host.ts:35` · constant · ×0 files · ×0 uses

```ts
export const TOOL_SERVER_NAME
```

<a id="interface-ToolHostOptions"></a>

**`ToolHostOptions`** · `pi-host/src/tools/host.ts:48-61` · type · ×0 files · ×0 uses

```ts
export type ToolHostOptions
```
