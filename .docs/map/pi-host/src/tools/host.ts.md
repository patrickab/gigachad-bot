# `pi-host/src/tools/host.ts`

pi-host's tool server: one harness-bridge kit server named `gigachad` for pi-host's lifetime, serving the tools of…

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
| [`ToolHost`](#interface-ToolHost) | type | ×1 | ×2 |  | `pi-host/src/tools/host.ts:56-61` |
| [`startToolHost`](#interface-startToolHost) | function | ×1 | ×1 |  | `pi-host/src/tools/host.ts:63-109` |
| [`TOOL_SERVER_NAME`](#interface-TOOL_SERVER_NAME) | constant | ×0 | ×0 |  | `pi-host/src/tools/host.ts:32` |
| [`ToolHostOptions`](#interface-ToolHostOptions) | type | ×0 | ×0 |  | `pi-host/src/tools/host.ts:41-54` |

<a id="interface-ToolHost"></a>

**`ToolHost`** · `pi-host/src/tools/host.ts:56-61` · type · ×1 files · ×2 uses

```ts
export type ToolHost
```

<a id="interface-startToolHost"></a>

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

<a id="interface-TOOL_SERVER_NAME"></a>

**`TOOL_SERVER_NAME`** · `pi-host/src/tools/host.ts:32` · constant · ×0 files · ×0 uses

```ts
export const TOOL_SERVER_NAME
```

<a id="interface-ToolHostOptions"></a>

**`ToolHostOptions`** · `pi-host/src/tools/host.ts:41-54` · type · ×0 files · ×0 uses

```ts
export type ToolHostOptions
```
