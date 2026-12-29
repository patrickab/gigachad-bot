# `src/frontend/features/conversation/tools/renderers.ts`

The registry through which a feature gives a tool its own display in chat and agent transcripts.

Tools such as codemode, factory and memory register a renderer by name, and the desktop transcripts ask the registry before showing the default tool row; the phone's transcripts do not ask it. A second registry does the same for a tool's text output by kind.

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
- The app shell imports the renderers that another feature's rows need, e.g. the memory tool's for the chat

## Directory

- [`src/frontend/features/conversation/tools/`](../tools.md)

## Imports

- [`src/frontend/features/conversation/tools/types.ts`](types.ts.md)

## Imported by

- [`src/frontend/features/chat/toolRenderers.tsx`](../../chat/toolRenderers.tsx.md)
- [`src/frontend/features/conversation/tools/CodemodeTool.tsx`](CodemodeTool.tsx.md)
- [`src/frontend/features/conversation/tools/ToolCallRow.tsx`](ToolCallRow.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../../pi/ThreadTranscript.tsx.md)
- [`src/frontend/features/pi/renderers.ts`](../../pi/renderers.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerToolRenderer`](#interface-registerToolRenderer) | function | ×5 | ×4 | Render `toolName`'s calls with `render`, replacing an earlier registration. | `src/frontend/features/conversation/tools/renderers.ts:16-18` |
| [`renderToolCall`](#interface-renderToolCall) | function | ×3 | ×2 | `call` through its tool's renderer, which gets `fallback` as `next`; `fallback()` without one. | `src/frontend/features/conversation/tools/renderers.ts:21-24` |
| [`ToolDisplay`](#interface-ToolDisplay) | interface | ×2 | ×2 | How a row shows its tool instead of the raw name and category icon. | `src/frontend/features/conversation/tools/renderers.ts:8-11` |
| [`ToolRenderer`](#interface-ToolRenderer) | type | ×0 | ×0 |  | `src/frontend/features/conversation/tools/renderers.ts:6` |

<a id="interface-registerToolRenderer"></a>

**`registerToolRenderer`** · `src/frontend/features/conversation/tools/renderers.ts:16-18` · function · ×5 files · ×4 uses

```ts
export function registerToolRenderer(toolName: string, render: ToolRenderer): void
```

Render `toolName`'s calls with `render`, replacing an earlier registration.

<a id="interface-renderToolCall"></a>

**`renderToolCall`** · `src/frontend/features/conversation/tools/renderers.ts:21-24` · function · ×3 files · ×2 uses

```ts
export function renderToolCall(call: ToolCall, run: ToolRun | undefined, fallback: () => ReactNode): ReactNode
```

`call` through its tool's renderer, which gets `fallback` as `next`; `fallback()` without one.

<a id="interface-ToolDisplay"></a>

**`ToolDisplay`** · `src/frontend/features/conversation/tools/renderers.ts:8-11` · interface · ×2 files · ×2 uses

```ts
export interface ToolDisplay
```

How a row shows its tool instead of the raw name and category icon.

<a id="interface-ToolRenderer"></a>

**`ToolRenderer`** · `src/frontend/features/conversation/tools/renderers.ts:6` · type · ×0 files · ×0 uses

```ts
export type ToolRenderer
```
