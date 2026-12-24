# `genai-host/src/tools/widget.ts`

The `show_widget` tool of gigachad's MCP tool server: an HTML page the agent shows the user in the thread's file panel.

## Directory

- [`genai-host/src/tools/`](../tools.md)

## Imports

- [`genai-host/src/json.ts`](../json.ts.md)
- [`genai-host/src/tools/deps.ts`](deps.ts.md)

## Imported by

- [`genai-host/src/tools/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`widgetTools`](#interface-widgetTools) | constant | ×1 | ×1 |  | `genai-host/src/tools/widget.ts:45-106` |
| [`applyEdits`](#interface-applyEdits) | function | ×0 | ×0 | `html` with every edit applied in order; each `old` must occur exactly once. | `genai-host/src/tools/widget.ts:28-37` |

<a id="interface-widgetTools"></a>

**`widgetTools`** · `genai-host/src/tools/widget.ts:45-106` · constant · ×1 files · ×1 uses

```ts
export const widgetTools: ToolFactory
```

<a id="interface-applyEdits"></a>

**`applyEdits`** · `genai-host/src/tools/widget.ts:28-37` · function · ×0 files · ×0 uses

```ts
export function applyEdits(html: string, edits: readonly Edit[]): string
```

`html` with every edit applied in order; each `old` must occur exactly once.
