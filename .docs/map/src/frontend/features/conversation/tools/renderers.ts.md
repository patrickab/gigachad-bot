# `src/frontend/features/conversation/tools/renderers.ts`

The registry through which a feature gives a tool its own row in chat and agent transcripts.

Tools such as codemode, factory and user memory register a renderer by name. Chats and the desktop's agent transcripts ask the registry before showing the default tool row.

Consumes:
- The base name of a tool, its name without the MCP server prefix

Provides:
- A tool renderer can replace the default row, wrap it, or pass on a single call by returning next()
- A call goes to the renderer of its full name, else to that of its base name, so one registration covers a tool under any MCP server

Invariants:
- Registration happens as a side effect of importing the registering module: a renderer that is not imported does not exist
- A later registration under the same name replaces the earlier one

State:
- A module-level map of tool renderers that lasts as long as the page

Facts:
- Names match exactly, including case
- A base-name registration also takes the calls of a same-named tool of any other MCP server

## Directory

- [`src/frontend/features/conversation/tools/`](../tools.md)

## Imports

- [`src/frontend/features/conversation/tools/format.ts`](format.ts.md)
- [`src/frontend/features/conversation/tools/types.ts`](types.ts.md)

## Imported by

- [`src/frontend/features/chat/toolRenderers.tsx`](../../chat/toolRenderers.tsx.md)
- [`src/frontend/features/conversation/tools/CodemodeTool.tsx`](CodemodeTool.tsx.md)
- [`src/frontend/features/conversation/tools/MemoryTool.tsx`](MemoryTool.tsx.md)
- [`src/frontend/features/conversation/tools/ToolCallRow.tsx`](ToolCallRow.tsx.md)
- [`src/frontend/features/pi/ThreadTranscript.tsx`](../../pi/ThreadTranscript.tsx.md)
- [`src/frontend/features/pi/renderers.ts`](../../pi/renderers.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerToolRenderer`](#interface-registerToolRenderer) | function | ×5 | ×4 | Render `toolName`'s calls with `render`, replacing an earlier registration. | `src/frontend/features/conversation/tools/renderers.ts:17-19` |
| [`renderToolCall`](#interface-renderToolCall) | function | ×3 | ×2 | `call` through the renderer of its full or else its base name, which gets `fallback` as `next`; `fallback()` without… | `src/frontend/features/conversation/tools/renderers.ts:22-25` |
| [`ToolDisplay`](#interface-ToolDisplay) | interface | ×2 | ×2 | How a row shows its tool instead of the raw name and category icon. | `src/frontend/features/conversation/tools/renderers.ts:9-12` |
| [`ToolRenderer`](#interface-ToolRenderer) | type | ×0 | ×0 |  | `src/frontend/features/conversation/tools/renderers.ts:7` |

<a id="interface-registerToolRenderer"></a>

**`registerToolRenderer`** · `src/frontend/features/conversation/tools/renderers.ts:17-19` · function · ×5 files · ×4 uses

```ts
export function registerToolRenderer(toolName: string, render: ToolRenderer): void
```

Render `toolName`'s calls with `render`, replacing an earlier registration.

<a id="interface-renderToolCall"></a>

**`renderToolCall`** · `src/frontend/features/conversation/tools/renderers.ts:22-25` · function · ×3 files · ×2 uses

```ts
export function renderToolCall(call: ToolCall, run: ToolRun | undefined, fallback: () => ReactNode): ReactNode
```

`call` through the renderer of its full or else its base name, which gets `fallback` as `next`; `fallback()` without one.

<a id="interface-ToolDisplay"></a>

**`ToolDisplay`** · `src/frontend/features/conversation/tools/renderers.ts:9-12` · interface · ×2 files · ×2 uses

```ts
export interface ToolDisplay
```

How a row shows its tool instead of the raw name and category icon.

<a id="interface-ToolRenderer"></a>

**`ToolRenderer`** · `src/frontend/features/conversation/tools/renderers.ts:7` · type · ×0 files · ×0 uses

```ts
export type ToolRenderer
```
