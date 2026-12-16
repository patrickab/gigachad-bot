# `src/frontend/features/conversation/tools/renderers.ts`

The tool rows' extension points, shared by the Pi transcript and the chat: native React UI for a tool, and its display…

## Directory

- [`src/frontend/features/conversation/tools/`](../tools.md)

## Imports

- [`src/frontend/features/conversation/tools/types.ts`](types.ts.md)

## Imported by

- [`src/frontend/features/chat/toolRenderers.tsx`](../../chat/toolRenderers.tsx.md)
- [`src/frontend/features/conversation/tools/ToolCallRow.tsx`](ToolCallRow.tsx.md)
- [`src/frontend/features/pi/renderers.ts`](../../pi/renderers.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerToolRenderer`](#interface-registerToolRenderer) | function | ×3 | ×2 | Render `toolName`'s calls with `render`, in place of an earlier registration of that name. | `src/frontend/features/conversation/tools/renderers.ts:23-25` |
| [`renderToolCall`](#interface-renderToolCall) | function | ×3 | ×2 | `call` through its tool's renderer, which gets `fallback` (the default row) as `next`; `fallback()` without one. | `src/frontend/features/conversation/tools/renderers.ts:28-31` |
| [`ToolDisplay`](#interface-ToolDisplay) | interface | ×1 | ×1 | How a row shows its tool instead of the raw name and category icon. | `src/frontend/features/conversation/tools/renderers.ts:15-18` |
| [`ToolRenderer`](#interface-ToolRenderer) | type | ×0 | ×0 |  | `src/frontend/features/conversation/tools/renderers.ts:13` |

<a id="interface-registerToolRenderer"></a>

**`registerToolRenderer`** · `src/frontend/features/conversation/tools/renderers.ts:23-25` · function · ×3 files · ×2 uses

```ts
export function registerToolRenderer(toolName: string, render: ToolRenderer): void
```

Render `toolName`'s calls with `render`, in place of an earlier registration of that name.

<a id="interface-renderToolCall"></a>

**`renderToolCall`** · `src/frontend/features/conversation/tools/renderers.ts:28-31` · function · ×3 files · ×2 uses

```ts
export function renderToolCall(call: ToolCall, run: ToolRun | undefined, fallback: () => ReactNode): ReactNode
```

`call` through its tool's renderer, which gets `fallback` (the default row) as `next`; `fallback()` without one.

<a id="interface-ToolDisplay"></a>

**`ToolDisplay`** · `src/frontend/features/conversation/tools/renderers.ts:15-18` · interface · ×1 files · ×1 uses

```ts
export interface ToolDisplay
```

How a row shows its tool instead of the raw name and category icon.

<a id="interface-ToolRenderer"></a>

**`ToolRenderer`** · `src/frontend/features/conversation/tools/renderers.ts:13` · type · ×0 files · ×0 uses

```ts
export type ToolRenderer
```
