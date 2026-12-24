# `genai-host/src/tools/plugins.ts`

The `plugin_list` and `plugin_call` tools of gigachad's MCP tool server: an agent runs the same actions as the pages of…

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/json.ts`](../json.ts.md)
- [`genai-host/src/tools/backend.ts`](backend.ts.md)
- [`genai-host/src/tools/deps.ts`](deps.ts.md)

## Imported by

- [`genai-host/src/engine/roleDefinition.ts`](../engine/roleDefinition.ts.md)
- [`genai-host/src/tools/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PLUGIN_TOOLS`](#interface-PLUGIN_TOOLS) | constant | ×1 | ×2 |  | `genai-host/src/tools/plugins.ts:11` |
| [`pluginTools`](#interface-pluginTools) | constant | ×1 | ×1 |  | `genai-host/src/tools/plugins.ts:21-73` |

<a id="interface-PLUGIN_TOOLS"></a>

**`PLUGIN_TOOLS`** · `genai-host/src/tools/plugins.ts:11` · constant · ×1 files · ×2 uses

```ts
export const PLUGIN_TOOLS: readonly string[]
```

<a id="interface-pluginTools"></a>

**`pluginTools`** · `genai-host/src/tools/plugins.ts:21-73` · constant · ×1 files · ×1 uses

```ts
export const pluginTools: ToolFactory
```
