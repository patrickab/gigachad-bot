# `src/frontend/features/chat/answerSegments.ts`

Splits a chat answer into its reasoning and its text, in the order the model wrote them.

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/packages/chat-ui/src/index.ts`](../../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/features/chat/ChatContainer.tsx`](ChatContainer.tsx.md)
- [`src/frontend/features/chat/messages/ChatMessage.tsx`](messages/ChatMessage.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`answerText`](#interface-answerText) | function | ×1 | ×1 | The answer without its reasoning. | `src/frontend/features/chat/answerSegments.ts:77-79` |
| [`segmentsHead`](#interface-segmentsHead) | function | ×1 | ×1 | The first segments, up to a collapsed card's share of answer text; reasoning does not count. | `src/frontend/features/chat/answerSegments.ts:60-74` |
| [`splitAnswer`](#interface-splitAnswer) | function | ×1 | ×1 | The answer's segments, never empty ones; reasoning blocks with nothing between them are one segment. | `src/frontend/features/chat/answerSegments.ts:28-57` |
| [`AnswerSegment`](#interface-AnswerSegment) | interface | ×0 | ×0 |  | `src/frontend/features/chat/answerSegments.ts:12-17` |

<a id="interface-answerText"></a>

**`answerText`** · `src/frontend/features/chat/answerSegments.ts:77-79` · function · ×1 files · ×1 uses

```ts
export function answerText(content: string): string
```

The answer without its reasoning.

<a id="interface-segmentsHead"></a>

**`segmentsHead`** · `src/frontend/features/chat/answerSegments.ts:60-74` · function · ×1 files · ×1 uses

```ts
export function segmentsHead(segments: readonly AnswerSegment[]): AnswerSegment[]
```

The first segments, up to a collapsed card's share of answer text; reasoning does not count.

<a id="interface-splitAnswer"></a>

**`splitAnswer`** · `src/frontend/features/chat/answerSegments.ts:28-57` · function · ×1 files · ×1 uses

```ts
export function splitAnswer(content: string, isStreaming = false): AnswerSegment[]
```

The answer's segments, never empty ones; reasoning blocks with nothing between them are one segment.

<a id="interface-AnswerSegment"></a>

**`AnswerSegment`** · `src/frontend/features/chat/answerSegments.ts:12-17` · interface · ×0 files · ×0 uses

```ts
export interface AnswerSegment
```
