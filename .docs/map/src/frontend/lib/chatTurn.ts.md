# `src/frontend/lib/chatTurn.ts`

Runs one turn of the plain chat: builds the model's history, streams the reply, and saves without losing others' turns.

It is the part of a chat turn without any user interface, meant for the desktop chat and the phone's chat; the small assistant chat uses only its history and streams replies itself. It covers retrying a dead connection, folding stream events into the answer and closing off unfinished tool calls. Its guarded save keeps turns another device stored since this client last read or saved the chat.

Consumes:
- The data layer's chat stream, its event decoding and its connection pools
- The backend's guarded chat save, which answers 412 when the stored chat no longer has the expected revision
- Tool-call payloads, to find a mind map the answer produced
- The shared rule that ends reasoning still open in an answer before a line is added to it

Provides:
- The prior messages as the model reads them: hidden attachment text before user turns, answers without their reasoning, mind map output after assistant turns
- Whether the backend completed the reply; streaming failures other than an abort are written into the answer instead of thrown
- The text of an error event or a transport failure is appended as answer text, also during open reasoning: that reasoning is closed first
- A save that puts added turns behind those another device stored, and rejects any other change of a chat continued elsewhere
- Added turns an earlier save already stored, its answer lost, are not added again when the stored chat continues the base and the saved messages continue the stored chat
- The one comparison of conversations, by role and text only, also for the desktop's saves, which carry another device's turns into the shown chat and into waiting saves

Invariants:
- Every exit settles tool calls still running, so a saved chat never reloads with a spinner
- A stream is sent again only when it died before its first event, at most twice, each time over a fresh connection pool
- Whether the stored chat was continued elsewhere is decided here: callers hold the base the last save answered. The desktop itself refuses only a waiting save into which it cannot carry another device's turns
- Held text is flushed before an error is appended, or the check for open reasoning would miss a tag still held

Facts:
- The answer message is mutated in place, so callers have to publish copies when told it changed
- The transport repeats a save whose answer was lost, so a refused save is also compared with what was last sent; without that, merged turns would be added twice
- Behind a stored chat shorter than the base only the added turns go, so turns another device removed do not come back
- A save that lands, loses its answer and is followed by another device's turn before this client's next save adds its turn twice: accepted, no guard
- A chat deleted meanwhile is not recreated: the read's 404 reaches the caller
- The backend keeps the stored messages when a save sends none, yet the save answers the empty list it was given
- Text can be paced by a sink the caller supplies; held text is flushed at once before an error, but played out to its end on `done`
- An abort keeps what has streamed and adds no error text
- A stream that ends without `done` or `error` resolves to not completed, but the answer's text says nothing about the cut
- An assistant message with neither answer text nor a mind map is left out of the history
- Only reasoning is stripped from a stored answer: an error appended to it is not recognised as one
- Only network-type failures (TypeError) make a stream start again

## Directory

- [`src/frontend/lib/`](../lib.md)

## Imports

- [`src/frontend/lib/answerSegments.ts`](answerSegments.ts.md)
- [`src/frontend/lib/client/index.ts`](client/index.ts.md)
- [`src/frontend/lib/domain/types.ts`](domain/types.ts.md)
- [`src/frontend/lib/toolCalls.ts`](toolCalls.ts.md)
- [`src/frontend/lib/utils.ts`](utils.ts.md)

## Imported by

- [`src/frontend/components/content/AssistantChat.tsx`](../components/content/AssistantChat.tsx.md)
- [`src/frontend/features/chat/chatStore.ts`](../features/chat/chatStore.ts.md)
- [`src/frontend/features/mobile/chat/useChatSession.ts`](../features/mobile/chat/useChatSession.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`buildHistory`](#interface-buildHistory) | function | ×3 | ×3 | The prior messages as the model reads them: hidden attachment text before user turns, answers without their reasoning,… | `src/frontend/lib/chatTurn.ts:32-43` |
| [`streamChatReply`](#interface-streamChatReply) | function | ×2 | ×2 | Stream the reply to `request` into `answer`. Resolves to whether the backend completed it (`done`). | `src/frontend/lib/chatTurn.ts:77-139` |
| [`ChatHistoryEntry`](#interface-ChatHistoryEntry) | type | ×1 | ×1 |  | `src/frontend/lib/chatTurn.ts:17` |
| [`ChatReplyHandlers`](#interface-ChatReplyHandlers) | interface | ×0 | ×0 |  | `src/frontend/lib/chatTurn.ts:54-62` |
| [`ReplyTextSink`](#interface-ReplyTextSink) | interface | ×0 | ×0 | Takes the reply's text as it streams; the desktop paces it, by default it lands at once. | `src/frontend/lib/chatTurn.ts:46-52` |

<a id="interface-buildHistory"></a>

**`buildHistory`** · `src/frontend/lib/chatTurn.ts:32-43` · function · ×3 files · ×3 uses

```ts
export function buildHistory(messages: Message[]): ChatHistoryEntry[]
```

The prior messages as the model reads them: hidden attachment text before user turns, answers without their reasoning,
mind map output after assistant turns. An answer of nothing but reasoning is left out.

<a id="interface-streamChatReply"></a>

**`streamChatReply`** · `src/frontend/lib/chatTurn.ts:77-139` · function · ×2 files · ×2 uses

```ts
export async function streamChatReply(request: ChatRequest, answer: Message, handlers: ChatReplyHandlers): Promise<boolean>
```

Stream the reply to `request` into `answer`. Resolves to whether the backend completed it (`done`).

- An abort keeps what streamed; an error event or a transport failure is appended to the answer as its last text

<a id="interface-ChatHistoryEntry"></a>

**`ChatHistoryEntry`** · `src/frontend/lib/chatTurn.ts:17` · type · ×1 files · ×1 uses

```ts
export type ChatHistoryEntry
```

<a id="interface-ChatReplyHandlers"></a>

**`ChatReplyHandlers`** · `src/frontend/lib/chatTurn.ts:54-62` · interface · ×0 files · ×0 uses

```ts
export interface ChatReplyHandlers
```

<a id="interface-ReplyTextSink"></a>

**`ReplyTextSink`** · `src/frontend/lib/chatTurn.ts:46-52` · interface · ×0 files · ×0 uses

```ts
export interface ReplyTextSink
```

Takes the reply's text as it streams; the desktop paces it, by default it lands at once.
