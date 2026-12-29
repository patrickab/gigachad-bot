# `src/frontend/features/conversation/answerPassage.ts`

Reads the text a user selected inside an agent's answer, to ask about it or comment on it.

Consumes:
- Answers marked in the page as `.gc-turn-region[data-role="answer"]`
- The shared reading of a passage's text

Provides:
- The selected passage, or null when the selection does not start in an answer or has no text
- All answers count as one unreadable document, `your reply`, since the agent wrote them and finds the quote itself

## Directory

- [`src/frontend/features/conversation/`](../conversation.md)

## Imports

- [`src/frontend/components/content/passages/Passages.tsx`](../../components/content/passages/Passages.tsx.md)
- [`src/frontend/components/content/passages/passageText.ts`](../../components/content/passages/passageText.ts.md)
- [`src/frontend/components/content/passages/shownText.ts`](../../components/content/passages/shownText.ts.md)

## Imported by

- [`src/frontend/features/chat/ChatContainer.tsx`](../chat/ChatContainer.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`REPLY`](#interface-REPLY) | constant | ×2 | ×2 | Every answer is one document: the agent wrote them and finds the quote itself | `src/frontend/features/conversation/answerPassage.ts:8` |
| [`readAnswerPassage`](#interface-readAnswerPassage) | function | ×2 | ×2 | `range`, the current selection, when it lies in one answer. | `src/frontend/features/conversation/answerPassage.ts:11-15` |

<a id="interface-REPLY"></a>

**`REPLY`** · `src/frontend/features/conversation/answerPassage.ts:8` · constant · ×2 files · ×2 uses

```ts
export const REPLY
```

Every answer is one document: the agent wrote them and finds the quote itself

<a id="interface-readAnswerPassage"></a>

**`readAnswerPassage`** · `src/frontend/features/conversation/answerPassage.ts:11-15` · function · ×2 files · ×2 uses

```ts
export function readAnswerPassage(range: Range): ReadPassage | null
```

`range`, the current selection, when it lies in one answer.
