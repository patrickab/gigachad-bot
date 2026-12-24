# `genai-host/src/tools/host.ts`

genai-host's tool server: one harness-bridge kit server named `gigachad` for genai-host's lifetime, serving the tools…

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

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
| [`TOOL_SERVER_STATE_PATH`](#interface-TOOL_SERVER_STATE_PATH) | constant | ×1 | ×1 | The bound-token state file `startToolHost` uses by default. | `genai-host/src/tools/host.ts:37` |
| [`ToolHost`](#interface-ToolHost) | type | ×1 | ×2 |  | `genai-host/src/tools/host.ts:63-70` |
| [`startToolHost`](#interface-startToolHost) | function | ×1 | ×1 |  | `genai-host/src/tools/host.ts:72-137` |
| [`TOOL_SERVER_NAME`](#interface-TOOL_SERVER_NAME) | constant | ×0 | ×0 |  | `genai-host/src/tools/host.ts:35` |
| [`ToolHostOptions`](#interface-ToolHostOptions) | type | ×0 | ×0 |  | `genai-host/src/tools/host.ts:48-61` |

<a id="interface-TOOL_SERVER_STATE_PATH"></a>

**`TOOL_SERVER_STATE_PATH`** · `genai-host/src/tools/host.ts:37` · constant · ×1 files · ×1 uses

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

**`startToolHost`** · `genai-host/src/tools/host.ts:72-137` · function · ×1 files · ×1 uses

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

**`TOOL_SERVER_NAME`** · `genai-host/src/tools/host.ts:35` · constant · ×0 files · ×0 uses

```ts
export const TOOL_SERVER_NAME
```

<a id="interface-ToolHostOptions"></a>

**`ToolHostOptions`** · `genai-host/src/tools/host.ts:48-61` · type · ×0 files · ×0 uses

```ts
export type ToolHostOptions
```
