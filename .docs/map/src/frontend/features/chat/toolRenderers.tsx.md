# `src/frontend/features/chat/toolRenderers.tsx`

Renders a tool call's card in a chat message, choosing the renderer by the family `toolPayload` returns.

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/PlotElement.tsx`](../../components/content/PlotElement.tsx.md)
- [`src/frontend/features/chat/messages/SandboxOutputElement.tsx`](messages/SandboxOutputElement.tsx.md)
- [`src/frontend/features/chat/toolRun.tsx`](toolRun.tsx.md)
- [`src/frontend/features/chat/tools.ts`](tools.ts.md)
- [`src/frontend/features/conversation/tools/ToolCallRow.tsx`](../conversation/tools/ToolCallRow.tsx.md)
- [`src/frontend/features/conversation/tools/renderers.ts`](../conversation/tools/renderers.ts.md)
- [`src/frontend/features/learn/LearnSessionLink.tsx`](../learn/LearnSessionLink.tsx.md)
- [`src/frontend/hooks/useThemeName.ts`](../../hooks/useThemeName.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../lib/domain/types.ts.md)
- [`src/frontend/lib/toolCalls.ts`](../../lib/toolCalls.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)
- [`src/frontend/packages/chat-ui/src/code.css`](../../packages/chat-ui/src/code.css.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/features/chat/ChatPair.tsx`](ChatPair.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ChatToolCall`](#interface-ChatToolCall) | constant | ×1 | ×1 | One chat tool call as Pi's tool row, through the registered renderers, then the family's result under it. Re-renders… | `src/frontend/features/chat/toolRenderers.tsx:108-115` |

<a id="interface-ChatToolCall"></a>

**`ChatToolCall`** · `src/frontend/features/chat/toolRenderers.tsx:108-115` · constant · ×1 files · ×1 uses

```tsx
export const ChatToolCall
```

One chat tool call as Pi's tool row, through the registered renderers, then the family's result under it. Re-renders only when its record is replaced.
