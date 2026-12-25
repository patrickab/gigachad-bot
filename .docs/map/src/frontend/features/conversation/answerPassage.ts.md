# `src/frontend/features/conversation/answerPassage.ts`

The selected passage of an answer in a conversation, for `Passages`: Markdown, with formulas and code as their source.

## Directory

- [`src/frontend/features/conversation/`](../conversation.md)

## Imports

- [`src/frontend/components/content/markdown/selectionToMarkdown.ts`](../../components/content/markdown/selectionToMarkdown.ts.md)
- [`src/frontend/components/content/passages/Passages.tsx`](../../components/content/passages/Passages.tsx.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/features/chat/ChatContainer.tsx`](../chat/ChatContainer.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readAnswerPassage`](#interface-readAnswerPassage) | function | ×2 | ×2 | `range`, the current selection, when it lies in one answer; a triple click's range may end at the start of whatever… | `src/frontend/features/conversation/answerPassage.ts:26-37` |

<a id="interface-readAnswerPassage"></a>

**`readAnswerPassage`** · `src/frontend/features/conversation/answerPassage.ts:26-37` · function · ×2 files · ×2 uses

```ts
export function readAnswerPassage(range: Range): ReadPassage | null
```

`range`, the current selection, when it lies in one answer; a triple click's range may end at the start of whatever follows it.
