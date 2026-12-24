# `src/frontend/features/conversation/tools/renderers.ts`

The registry through which a feature gives a tool its own display in chat and agent transcripts.

Tools such as codemode, factory and memory register a renderer by name, and the transcripts ask the registry before showing the default tool row. A second registry does the same for a tool's text output by kind.

Provides:
- A tool renderer can replace the default row, wrap it, or pass on a single call by returning next()
- Output renderers are tried in registration order and end in the caller's fallback

Invariants:
- Registration happens as a side effect of importing the registering module: a renderer that is not imported does not exist
- A later registration under the same name or kind replaces the earlier one; an output kind keeps its place in the order

State:
- Two module-level maps, for tool renderers and for output renderers, that last as long as the page

Facts:
- No tool row runs its output through the output renderers: only tests call that half, so registering an output renderer has no visible effect in the app
- Tool names match exactly, including case

## Directory

- [`src/frontend/features/conversation/tools/`](../tools.md)

## Imports

- [`src/frontend/features/conversation/tools/types.ts`](types.ts.md)

## Imported by

- [`src/frontend/features/chat/toolRenderers.tsx`](../../chat/toolRenderers.tsx.md)
- [`src/frontend/features/conversation/tools/CodemodeTool.tsx`](CodemodeTool.tsx.md)
- [`src/frontend/features/conversation/tools/ToolCallRow.tsx`](ToolCallRow.tsx.md)
- [`src/frontend/features/conversation/tools/htmlOutput.tsx`](htmlOutput.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../../pi/ThreadTranscript.tsx.md)
- [`src/frontend/features/pi/renderers.ts`](../../pi/renderers.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerToolRenderer`](#interface-registerToolRenderer) | function | ×4 | ×3 | Render `toolName`'s calls with `render`, in place of an earlier registration of that name. | `src/frontend/features/conversation/tools/renderers.ts:26-28` |
| [`renderToolCall`](#interface-renderToolCall) | function | ×3 | ×2 | `call` through its tool's renderer, which gets `fallback` (the default row) as `next`; `fallback()` without one. | `src/frontend/features/conversation/tools/renderers.ts:31-34` |
| [`ToolDisplay`](#interface-ToolDisplay) | interface | ×2 | ×2 | How a row shows its tool instead of the raw name and category icon. | `src/frontend/features/conversation/tools/renderers.ts:18-21` |
| [`registerOutputRenderer`](#interface-registerOutputRenderer) | function | ×1 | ×1 | Render tool output of `kind` with `render`, in place of an earlier registration of that kind. | `src/frontend/features/conversation/tools/renderers.ts:41-43` |
| [`OutputRenderer`](#interface-OutputRenderer) | type | ×0 | ×0 |  | `src/frontend/features/conversation/tools/renderers.ts:36` |
| [`ToolRenderer`](#interface-ToolRenderer) | type | ×0 | ×0 |  | `src/frontend/features/conversation/tools/renderers.ts:16` |
| [`renderToolOutput`](#interface-renderToolOutput) | function | ×0 | ×0 | A tool's text output through the output renderers, each passing on by `next()`; `fallback()` when none renders it. | `src/frontend/features/conversation/tools/renderers.ts:46-51` |

<a id="interface-registerToolRenderer"></a>

**`registerToolRenderer`** · `src/frontend/features/conversation/tools/renderers.ts:26-28` · function · ×4 files · ×3 uses

```ts
export function registerToolRenderer(toolName: string, render: ToolRenderer): void
```

Render `toolName`'s calls with `render`, in place of an earlier registration of that name.

<a id="interface-renderToolCall"></a>

**`renderToolCall`** · `src/frontend/features/conversation/tools/renderers.ts:31-34` · function · ×3 files · ×2 uses

```ts
export function renderToolCall(call: ToolCall, run: ToolRun | undefined, fallback: () => ReactNode): ReactNode
```

`call` through its tool's renderer, which gets `fallback` (the default row) as `next`; `fallback()` without one.

<a id="interface-ToolDisplay"></a>

**`ToolDisplay`** · `src/frontend/features/conversation/tools/renderers.ts:18-21` · interface · ×2 files · ×2 uses

```ts
export interface ToolDisplay
```

How a row shows its tool instead of the raw name and category icon.

<a id="interface-registerOutputRenderer"></a>

**`registerOutputRenderer`** · `src/frontend/features/conversation/tools/renderers.ts:41-43` · function · ×1 files · ×1 uses

```ts
export function registerOutputRenderer(kind: string, render: OutputRenderer): void
```

Render tool output of `kind` with `render`, in place of an earlier registration of that kind.

<a id="interface-OutputRenderer"></a>

**`OutputRenderer`** · `src/frontend/features/conversation/tools/renderers.ts:36` · type · ×0 files · ×0 uses

```ts
export type OutputRenderer
```

<a id="interface-ToolRenderer"></a>

**`ToolRenderer`** · `src/frontend/features/conversation/tools/renderers.ts:16` · type · ×0 files · ×0 uses

```ts
export type ToolRenderer
```

<a id="interface-renderToolOutput"></a>

**`renderToolOutput`** · `src/frontend/features/conversation/tools/renderers.ts:46-51` · function · ×0 files · ×0 uses

```ts
export function renderToolOutput(content: string, fallback: () => ReactNode): ReactNode
```

A tool's text output through the output renderers, each passing on by `next()`; `fallback()` when none renders it.
