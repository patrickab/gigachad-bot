# `pi-host/src/tools/host.ts`

Starts pi-host's gigachad MCP tool server with its tools, persistent token state and secret handling.

One ToolServer named gigachad for pi-host's lifetime on a fixed loopback port, so MCP urls in stored thread definitions stay valid across restarts. Bound tokens persist in tool-server.json (list of {token, session, role, tools}); the engine bridge's thread setup refresh reads it to learn a thread's role and granted tools.

Consumes:
- GIGACHAD_TOOLS_PORT (default 8320)
- GIGACHAD_TOOLS_STATE_DIR / pi-host state dir for tool-server.json
- GIGACHAD_TOOLS_TOKEN (fixed terminal-Pi token)
- backend internal routes, roles/<role>.secrets

Provides:
- startToolHost -> {server (ToolServer), statePath (tool-server.json), handle (PUT /tools/secret-values/{id}), close}
- TOOL_SERVER_STATE_PATH: the default tool-server.json path in the tool state dir

Invariants:
- The kit has no API to change a bound token's tools; a second token may be bound to the same session
- The kit's TokenStore reads the state file at start and rewrites it after every bind and revoke, so readers see the current bound tokens

## Directory

- [`pi-host/src/tools/`](../tools.md)

## Imports

- [`pi-host/src/engine/roleDefinition.ts`](../engine/roleDefinition.ts.md)
- [`pi-host/src/tools/backend.ts`](backend.ts.md)
- [`pi-host/src/tools/deps.ts`](deps.ts.md)
- [`pi-host/src/tools/index.ts`](index.ts.md)
- [`pi-host/src/tools/process.ts`](process.ts.md)

## Imported by

- [`pi-host/src/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TOOL_SERVER_STATE_PATH`](#interface-TOOL_SERVER_STATE_PATH) | constant | ×1 | ×1 | The bound-token state file `startToolHost` uses by default. | `pi-host/src/tools/host.ts:35` |
| [`ToolHost`](#interface-ToolHost) | type | ×1 | ×2 |  | `pi-host/src/tools/host.ts:59-66` |
| [`startToolHost`](#interface-startToolHost) | function | ×1 | ×1 |  | `pi-host/src/tools/host.ts:68-115` |
| [`TOOL_SERVER_NAME`](#interface-TOOL_SERVER_NAME) | constant | ×0 | ×0 |  | `pi-host/src/tools/host.ts:33` |
| [`ToolHostOptions`](#interface-ToolHostOptions) | type | ×0 | ×0 |  | `pi-host/src/tools/host.ts:44-57` |

<a id="interface-TOOL_SERVER_STATE_PATH"></a>

**`TOOL_SERVER_STATE_PATH`** · `pi-host/src/tools/host.ts:35` · constant · ×1 files · ×1 uses

```ts
export const TOOL_SERVER_STATE_PATH
```

The bound-token state file `startToolHost` uses by default.

<a id="interface-ToolHost"></a>

**`ToolHost`** · `pi-host/src/tools/host.ts:59-66` · type · ×1 files · ×2 uses

```ts
export type ToolHost
```

<a id="interface-startToolHost"></a>

**`startToolHost`** · `pi-host/src/tools/host.ts:68-115` · function · ×1 files · ×1 uses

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

**`TOOL_SERVER_NAME`** · `pi-host/src/tools/host.ts:33` · constant · ×0 files · ×0 uses

```ts
export const TOOL_SERVER_NAME
```

<a id="interface-ToolHostOptions"></a>

**`ToolHostOptions`** · `pi-host/src/tools/host.ts:44-57` · type · ×0 files · ×0 uses

```ts
export type ToolHostOptions
```
