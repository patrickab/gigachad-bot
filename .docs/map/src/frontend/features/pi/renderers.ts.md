# `src/frontend/features/pi/renderers.ts`

UI extension points of the Pi transcript (F2, F2b): native React UI for a tool or a `custom` message type.

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/conversation/tools/renderers.ts`](../conversation/tools/renderers.ts.md)
- [`src/frontend/features/pi/types.ts`](types.ts.md)

## Imported by

- [`src/frontend/features/pi/BrainstormDiffNotice.tsx`](BrainstormDiffNotice.tsx.md)
- [`src/frontend/features/pi/FactoryNotices.tsx`](FactoryNotices.tsx.md)
- [`src/frontend/features/pi/FactoryTool.tsx`](FactoryTool.tsx.md)
- [`src/frontend/features/pi/MemoryTool.tsx`](MemoryTool.tsx.md)
- [`src/frontend/features/pi/PiTranscript.tsx`](PiTranscript.tsx.md)
- [`src/frontend/features/pi/PrunedContext.tsx`](PrunedContext.tsx.md)
- [`src/frontend/features/pi/ShellNotices.tsx`](ShellNotices.tsx.md)
- [`src/frontend/features/pi/SubagentMessages.tsx`](SubagentMessages.tsx.md)
- [`src/frontend/features/pi/VideoPreview.tsx`](VideoPreview.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerMessageRenderer`](#interface-registerMessageRenderer) | function | ×6 | ×7 | Render `custom` messages of `customType` with `render`, in place of an earlier registration of that type. | `src/frontend/features/pi/renderers.ts:19-21` |
| [`registerToolRenderer`](../conversation/tools/renderers.ts.md#interface-registerToolRenderer) | re-export | ×2 | ×2 | from src/frontend/features/conversation/tools/renderers.ts | `src/frontend/features/pi/renderers.ts:12` |
| [`renderCustomMessage`](#interface-renderCustomMessage) | function | ×1 | ×1 | `message` through its `customType`'s renderer, which gets `fallback` (its text) as `next`; `fallback()` without one. | `src/frontend/features/pi/renderers.ts:24-27` |
| [`renderToolCall`](../conversation/tools/renderers.ts.md#interface-renderToolCall) | re-export | ×1 | ×1 | from src/frontend/features/conversation/tools/renderers.ts | `src/frontend/features/pi/renderers.ts:12` |
| [`MessageRenderer`](#interface-MessageRenderer) | type | ×0 | ×0 |  | `src/frontend/features/pi/renderers.ts:14` |

<a id="interface-registerMessageRenderer"></a>

**`registerMessageRenderer`** · `src/frontend/features/pi/renderers.ts:19-21` · function · ×6 files · ×7 uses

```ts
export function registerMessageRenderer(customType: string, render: MessageRenderer): void
```

Render `custom` messages of `customType` with `render`, in place of an earlier registration of that type.

<a id="interface-registerToolRenderer"></a>

**`registerToolRenderer`** · `src/frontend/features/pi/renderers.ts:12` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/features/conversation/tools/renderers.ts`](../conversation/tools/renderers.ts.md#interface-registerToolRenderer)

<a id="interface-renderCustomMessage"></a>

**`renderCustomMessage`** · `src/frontend/features/pi/renderers.ts:24-27` · function · ×1 files · ×1 uses

```ts
export function renderCustomMessage(message: CustomMessage, fallback: () => ReactNode): ReactNode
```

`message` through its `customType`'s renderer, which gets `fallback` (its text) as `next`; `fallback()` without one.

<a id="interface-renderToolCall"></a>

**`renderToolCall`** · `src/frontend/features/pi/renderers.ts:12` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/features/conversation/tools/renderers.ts`](../conversation/tools/renderers.ts.md#interface-renderToolCall)

<a id="interface-MessageRenderer"></a>

**`MessageRenderer`** · `src/frontend/features/pi/renderers.ts:14` · type · ×0 files · ×0 uses

```ts
export type MessageRenderer
```
