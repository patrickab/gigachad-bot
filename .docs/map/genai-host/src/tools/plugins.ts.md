# `genai-host/src/tools/plugins.ts`

The agent tools that list a project's plugins and run their actions, the same ones the plugin pages use.

Plugins are small apps a project brings along, run by the backend. With these tools an agent works on the same data the user sees on the plugin's page.

Consumes:
- The backend's plugin listing and call routes, addressed by the thread's workspace

Provides:
- Listing with each action's signature, and calls that return JSON
- The two tool names, by which the role setup grants them

Invariants:
- Only threads of a project with a plugin are granted these tools (engine/roleDefinition.ts); a terminal Pi's fixed token has them in any project

Facts:
- There are two fixed tools instead of one per action because a thread's tools are fixed by its grant: a new action needs no new grant
- Results are cut at 50000 characters, so cut JSON is not parseable
- A refusal by the backend becomes the tool's error result; other errors are thrown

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
| [`PLUGIN_TOOLS`](#interface-PLUGIN_TOOLS) | constant | ×1 | ×2 | Two tools instead of one per action: a thread's tools are fixed by its grant | `genai-host/src/tools/plugins.ts:17` |
| [`pluginTools`](#interface-pluginTools) | constant | ×1 | ×1 |  | `genai-host/src/tools/plugins.ts:27-82` |

<a id="interface-PLUGIN_TOOLS"></a>

**`PLUGIN_TOOLS`** · `genai-host/src/tools/plugins.ts:17` · constant · ×1 files · ×2 uses

```ts
export const PLUGIN_TOOLS: readonly string[]
```

Two tools instead of one per action: a thread's tools are fixed by its grant

<a id="interface-pluginTools"></a>

**`pluginTools`** · `genai-host/src/tools/plugins.ts:27-82` · constant · ×1 files · ×1 uses

```ts
export const pluginTools: ToolFactory
```
