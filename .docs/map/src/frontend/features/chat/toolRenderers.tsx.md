# `src/frontend/features/chat/toolRenderers.tsx`

Draws a chat's tool call: its row and, below it, the result such as a plot, diagram, sources or files.

The row is the same one agent sessions use. The result under it is chosen by the kind of payload the call carries.

Consumes:
- The payload family that the shared tool-call reader assigns to a record

Provides:
- The rendering of one chat tool call, with its result visible without opening the row

Invariants:
- Tool names are never checked here: classifying a call belongs to `lib/toolCalls.ts`

Facts:
- It re-renders only when its record object is replaced
- A running workspace call shows no result, since its outputs describe a finished run

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/PlotDraft.tsx`](../../components/content/PlotDraft.tsx.md)
- [`src/frontend/components/content/PlotElement.tsx`](../../components/content/PlotElement.tsx.md)
- [`src/frontend/features/chat/messages/SandboxOutputElement.tsx`](messages/SandboxOutputElement.tsx.md)
- [`src/frontend/features/chat/toolRun.tsx`](toolRun.tsx.md)
- [`src/frontend/features/chat/tools.ts`](tools.ts.md)
- [`src/frontend/features/conversation/tools/ToolCallRow.tsx`](../conversation/tools/ToolCallRow.tsx.md)
- [`src/frontend/features/conversation/tools/renderers.ts`](../conversation/tools/renderers.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/hooks/useThemeName.ts`](../../hooks/useThemeName.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/toolCalls.ts`](../../lib/toolCalls.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)
- [`src/frontend/packages/chat-ui/src/code.css`](../../packages/chat-ui/src/code.css.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/features/chat/ChatPair.tsx`](ChatPair.tsx.md)
- [`src/frontend/features/mobile/chat/ChatConversation.tsx`](../mobile/chat/ChatConversation.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatToolCall`](#interface-ChatToolCall) | constant | ×1 | ×1 | One chat tool call as Pi's tool row, through the registered renderers, then the family's result under it. Re-renders… | `src/frontend/features/chat/toolRenderers.tsx:128-135` |
| [`PlotCallBody`](#interface-PlotCallBody) | function | ×1 | ×1 | What a plot's call shows: its draft as an image or its figure, the script, and the error of a failed one. Nothing for… | `src/frontend/features/chat/toolRenderers.tsx:55-77` |

<a id="interface-ChatToolCall"></a>

**`ChatToolCall`** · `src/frontend/features/chat/toolRenderers.tsx:128-135` · constant · ×1 files · ×1 uses

```tsx
export const ChatToolCall
```

One chat tool call as Pi's tool row, through the registered renderers, then the family's result under it. Re-renders only when its record is replaced.

<a id="interface-PlotCallBody"></a>

**`PlotCallBody`** · `src/frontend/features/chat/toolRenderers.tsx:55-77` · function · ×1 files · ×1 uses

```tsx
export function PlotCallBody({ record }: { record: ToolCallRecord })
```

What a plot's call shows: its draft as an image or its figure, the script, and the error of a failed one. Nothing for other tools.
