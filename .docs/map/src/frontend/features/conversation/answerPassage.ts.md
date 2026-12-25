# `src/frontend/features/conversation/answerPassage.ts`

The selected passage of an answer in a conversation, for `PassageComments`: Markdown, with formulas and code as their…

## Directory

- [`src/frontend/features/conversation/`](../conversation.md)

## Imports

- [`src/frontend/components/content/PassageComments.tsx`](../../components/content/PassageComments.tsx.md)
- [`src/frontend/components/content/markdown/selectionToMarkdown.ts`](../../components/content/markdown/selectionToMarkdown.ts.md)
- [`src/frontend/hooks/useSelectionAction.ts`](../../hooks/useSelectionAction.ts.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/features/chat/ChatContainer.tsx`](../chat/ChatContainer.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`commentLabel`](#interface-commentLabel) | function | ×2 | ×2 | A comment's name on its composer chip. | `src/frontend/features/conversation/answerPassage.ts:42-45` |
| [`readAnswerPassage`](#interface-readAnswerPassage) | function | ×2 | ×2 | The selection when it lies in one answer; a triple click's range may end at the start of whatever follows it. | `src/frontend/features/conversation/answerPassage.ts:26-39` |

<a id="interface-commentLabel"></a>

**`commentLabel`** · `src/frontend/features/conversation/answerPassage.ts:42-45` · function · ×2 files · ×2 uses

```ts
export function commentLabel(note: string): string
```

A comment's name on its composer chip.

<a id="interface-readAnswerPassage"></a>

**`readAnswerPassage`** · `src/frontend/features/conversation/answerPassage.ts:26-39` · function · ×2 files · ×2 uses

```ts
export function readAnswerPassage(root: HTMLElement): Passage | null
```

The selection when it lies in one answer; a triple click's range may end at the start of whatever follows it.
