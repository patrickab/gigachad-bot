# `src/frontend/lib/answerSegments.ts`

Splits a stored chat answer into the model's reasoning and its answer text, in the order they were written.

The backend stores reasoning inside the answer text, as one `<thought>` block per model round. The chat uses this split to show reasoning apart from the answer, and the history sent back to the model leaves the reasoning out.

Consumes:
- The `<thought>` block format the backend writes (`src/lib/assistant/toolcalling.py`)
- The chat library's preview length for collapsed answer cards

Provides:
- The non-empty segments of an answer, also while it streams
- The start of an answer for a collapsed card, and the answer without its reasoning
- The answer with its reasoning tags as line breaks, the text the chat view counts search hits in

Invariants:
- Segments keep the order of the raw answer, as the view looks up search hits counted over it in document order
- The untagged text must match what the backend's chat search counts in (`src/lib/content/chat_store.py`), else hit ordinals disagree
- While an answer streams, segments are only appended or grown, so their index can serve as a key

Facts:
- While streaming, a tag that has arrived only in part is hidden instead of shown as text
- Reasoning blocks with nothing between them become one segment
- An answer without reasoning is not trimmed, because its leading spaces are markdown
- A block without its end counts as unfinished reasoning, also in an answer that no longer streams
- Reasoning does not count towards the length of a collapsed card
- The backend writes one `<thought>` block per model round

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imports

- [`src/frontend/packages/chat-ui/src/index.ts`](../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/components/content/AssistantChat.tsx`](../components/content/AssistantChat.tsx.md)
- [`src/frontend/features/chat/ChatContainer.tsx`](../features/chat/ChatContainer.tsx.md)
- [`src/frontend/features/chat/messages/ChatMessage.tsx`](../features/chat/messages/ChatMessage.tsx.md)
- [`src/frontend/features/editor/useOcrStream.ts`](../features/editor/useOcrStream.ts.md)
- [`src/frontend/features/mobile/chat/ChatConversation.tsx`](../features/mobile/chat/ChatConversation.tsx.md)
- [`src/frontend/lib/chatTurn.ts`](chatTurn.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`answerText`](#interface-answerText) | function | ×5 | ×7 | The answer without its reasoning. While it streams, the beginning of a tag at its end is left out too. | `src/frontend/lib/answerSegments.ts:80-82` |
| [`splitAnswer`](#interface-splitAnswer) | function | ×2 | ×2 | The answer's segments, none empty; reasoning blocks with nothing between them are one. A segment's index stays the same… | `src/frontend/lib/answerSegments.ts:26-55` |
| [`segmentsHead`](#interface-segmentsHead) | function | ×1 | ×1 | The first segments, up to a collapsed card's share of answer text; reasoning does not count. | `src/frontend/lib/answerSegments.ts:58-72` |
| [`untaggedAnswer`](#interface-untaggedAnswer) | function | ×1 | ×1 | The answer with its reasoning tags as line breaks: the text the chat search counts its hits in. | `src/frontend/lib/answerSegments.ts:75-77` |
| [`AnswerSegment`](#interface-AnswerSegment) | interface | ×0 | ×0 |  | `src/frontend/lib/answerSegments.ts:7-12` |

<a id="interface-answerText"></a>

**`answerText`** · `src/frontend/lib/answerSegments.ts:80-82` · function · ×5 files · ×7 uses

```ts
export function answerText(content: string, isStreaming = false): string
```

The answer without its reasoning. While it streams, the beginning of a tag at its end is left out too.

<a id="interface-splitAnswer"></a>

**`splitAnswer`** · `src/frontend/lib/answerSegments.ts:26-55` · function · ×2 files · ×2 uses

```ts
export function splitAnswer(content: string, isStreaming = false): AnswerSegment[]
```

The answer's segments, none empty; reasoning blocks with nothing between them are one.
A segment's index stays the same while the answer streams.

<a id="interface-segmentsHead"></a>

**`segmentsHead`** · `src/frontend/lib/answerSegments.ts:58-72` · function · ×1 files · ×1 uses

```ts
export function segmentsHead(segments: readonly AnswerSegment[]): AnswerSegment[]
```

The first segments, up to a collapsed card's share of answer text; reasoning does not count.

<a id="interface-untaggedAnswer"></a>

**`untaggedAnswer`** · `src/frontend/lib/answerSegments.ts:75-77` · function · ×1 files · ×1 uses

```ts
export function untaggedAnswer(content: string): string
```

The answer with its reasoning tags as line breaks: the text the chat search counts its hits in.

<a id="interface-AnswerSegment"></a>

**`AnswerSegment`** · `src/frontend/lib/answerSegments.ts:7-12` · interface · ×0 files · ×0 uses

```ts
export interface AnswerSegment
```
