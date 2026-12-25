# `src/frontend/features/chat/messages/ChatMessage.tsx`

Draws one chat message: a question with its attachments, or an answer with its foldable reasoning.

Consumes:
- An answer split into reasoning and text segments, in the order the model wrote them

Provides:
- The message with its actions: edit for questions, copy and branch for answers
- Copying an answer takes its text without the reasoning and its tags; an answer without text offers no copy
- An answer with one fold per reasoning segment at its place in the text, also for collapsed previews
- One outline and one set of heading links for the whole answer, however many reasoning blocks lie between its texts
- A reveal counter that opens all reasoning of an answer in the commit it changes in, for search hits

Invariants:
- Message text sits in an element marked `data-chat-text="<index>:<role>"`, which the search highlight looks up
- The answer's texts are direct children of the answer's element, reasoning lies deeper: the outline and the heading links tell them apart by that
- Handlers passed in must be stable, and the message's index is bound here: a closure per render re-renders a settled message on every streamed frame
- Only the last segment of a streaming answer renders as streaming, and only unfinished reasoning pulses

State:
- Whether each reasoning fold is open, in component state

Facts:
- A heading link is resolved in its own text first, then in the whole answer
- The outline shows only once the answer has ended, and never in the compact form
- A closed fold mounts no reasoning, so the browser's own page search does not find text in it
- The fold's header is a button because the search highlight skips button text: any other element would count its label as a hit and shift the ordinals
- The waiting dot is suppressed while a tool call runs, which shows its own progress

## Directory

- [`src/frontend/features/chat/messages/`](../messages.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/markdown/Outline.tsx`](../../../components/content/markdown/Outline.tsx.md)
- [`src/frontend/components/content/markdown/anchors.ts`](../../../components/content/markdown/anchors.ts.md)
- [`src/frontend/features/conversation/MessageAttachments.tsx`](../../conversation/MessageAttachments.tsx.md)
- [`src/frontend/features/conversation/TurnQuestion.tsx`](../../conversation/TurnQuestion.tsx.md)
- [`src/frontend/lib/answerSegments.ts`](../../../lib/answerSegments.ts.md)
- [`src/frontend/lib/domain/types.ts`](../../../lib/domain/types.ts.md)

## Imported by

- [`src/frontend/features/chat/ChatPair.tsx`](../ChatPair.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AssistantMessageContent`](#interface-AssistantMessageContent) | function | ×1 | ×1 | An answer: its text with each reasoning block folded where the model wrote it. | `src/frontend/features/chat/messages/ChatMessage.tsx:96-115` |
| [`ChatMessage`](#interface-ChatMessage) | constant | ×1 | ×2 |  | `src/frontend/features/chat/messages/ChatMessage.tsx:168` |

<a id="interface-AssistantMessageContent"></a>

**`AssistantMessageContent`** · `src/frontend/features/chat/messages/ChatMessage.tsx:96-115` · function · ×1 files · ×1 uses

```tsx
export function AssistantMessageContent({ content, isStreaming = false, compact, headOnly = false, reasoningRevealSeq }: AssistantMessageContentProps)
```

An answer: its text with each reasoning block folded where the model wrote it.

<a id="interface-ChatMessage"></a>

**`ChatMessage`** · `src/frontend/features/chat/messages/ChatMessage.tsx:168` · constant · ×1 files · ×2 uses

```tsx
export const ChatMessage
```
