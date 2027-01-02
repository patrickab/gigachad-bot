# `src/frontend/features/chat/toolRenderers.tsx`

Draws a chat's tool call: its row and, below it, the result such as a plot, diagram or sources.

The row is the same one agent sessions use, unless the tool registered a renderer of its own, as the user memory tools do. The result under it is chosen by the kind of payload the call carries.

Consumes:
- The payload family that the shared tool-call reader assigns to a record
- The shared registry of per-tool rows

Provides:
- The rendering of one chat tool call, with a plot, diagram, mind map or sources visible without opening the row
- The body of a plot call on its own

Invariants:
- Tool names are never checked here to classify a call: that belongs to `lib/toolCalls.ts`

Facts:
- It re-renders only when its record object is replaced
- A generic payload draws nothing below the row
- The memory tools' rows exist in chats because this file imports the module that registers them

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/PlotDraft.tsx`](../../components/content/PlotDraft.tsx.md)
- [`src/frontend/components/content/PlotElement.tsx`](../../components/content/PlotElement.tsx.md)
- [`src/frontend/components/ui/Disclosure.tsx`](../../components/ui/Disclosure.tsx.md)
- [`src/frontend/features/chat/toolRun.tsx`](toolRun.tsx.md)
- [`src/frontend/features/chat/tools.ts`](tools.ts.md)
- [`src/frontend/features/conversation/tools/MemoryTool.tsx`](../conversation/tools/MemoryTool.tsx.md)
- [`src/frontend/features/conversation/tools/ToolCallRow.tsx`](../conversation/tools/ToolCallRow.tsx.md)
- [`src/frontend/features/conversation/tools/renderers.ts`](../conversation/tools/renderers.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/hooks/useThemeName.ts`](../../hooks/useThemeName.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/toolCalls.ts`](../../lib/toolCalls.ts.md)
- [`src/frontend/packages/chat-ui/src/code.css`](../../packages/chat-ui/src/code.css.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/features/chat/ChatPair.tsx`](ChatPair.tsx.md)
- [`src/frontend/features/mobile/chat/ChatConversation.tsx`](../mobile/chat/ChatConversation.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatToolCall`](#interface-ChatToolCall) | constant | ×1 | ×1 | Re-renders only when its record is replaced. | `src/frontend/features/chat/toolRenderers.tsx:98-105` |
| [`PlotCallBody`](#interface-PlotCallBody) | function | ×1 | ×1 | Nothing for calls that are no plot. | `src/frontend/features/chat/toolRenderers.tsx:36-58` |

<a id="interface-ChatToolCall"></a>

**`ChatToolCall`** · `src/frontend/features/chat/toolRenderers.tsx:98-105` · constant · ×1 files · ×1 uses

```tsx
export const ChatToolCall
```

Re-renders only when its record is replaced.

<a id="interface-PlotCallBody"></a>

**`PlotCallBody`** · `src/frontend/features/chat/toolRenderers.tsx:36-58` · function · ×1 files · ×1 uses

```tsx
export function PlotCallBody({ record }: { record: ToolCallRecord })
```

Nothing for calls that are no plot.
