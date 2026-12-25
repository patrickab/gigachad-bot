# `src/frontend/lib/chatTurn.ts`

Runs one turn of the plain chat: builds the model's history, streams the reply, and saves without losing others' turns.

It is the part of a chat turn without any user interface, meant for the desktop chat and the phone's chat; the small assistant chat uses only its history and streams replies itself. It covers retrying a dead connection, folding stream events into the answer and closing off unfinished tool calls. Its guarded save keeps turns another device stored since this client last read or saved the chat.

Consumes:
- The data layer's chat stream, its event decoding and its connection pools
- The backend's guarded chat save, which answers 412 when the stored chat no longer has the expected revision
- Tool-call payloads, to find the source of a mind map, Mermaid diagram or plot
- The shared rule that ends reasoning still open in an answer before a line is added to it

Provides:
- The prior messages as the model reads them: hidden attachment text before user turns, answers without their reasoning
- The source of the conversation's latest mind map, Mermaid diagram and plot script after the turn that drew it, so the model can revise it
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
- Older pictures of a kind are left out of the history; a plot without a script adds nothing, so an earlier script stays the latest
- An assistant message with neither answer text nor a latest picture source is left out of the history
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
- [`src/frontend/features/chat/useChatPersistence.ts`](../features/chat/useChatPersistence.ts.md)
- [`src/frontend/features/chat/useChatTurns.ts`](../features/chat/useChatTurns.ts.md)
- [`src/frontend/features/mobile/chat/useChatSession.ts`](../features/mobile/chat/useChatSession.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`buildHistory`](#interface-buildHistory) | function | ×3 | ×3 | The prior messages as the model reads them: hidden attachment text before user turns, answers without their reasoning,… | `src/frontend/lib/chatTurn.ts:47-59` |
| [`ChatBase`](#interface-ChatBase) | interface | ×2 | ×6 | The chat as this client last read or saved it. | `src/frontend/lib/chatTurn.ts:161` |
| [`ChatContinuedElsewhere`](#interface-ChatContinuedElsewhere) | class | ×2 | ×2 | The stored chat was continued elsewhere and `messages` changes what was there: nothing was written. | `src/frontend/lib/chatTurn.ts:167-172` |
| [`saveOverBase`](#interface-saveOverBase) | function | ×2 | ×2 | Save `messages`, which this client made from `base`. Resolves to what the file holds now, the next save's base. | `src/frontend/lib/chatTurn.ts:202-219` |
| [`startsWithConversation`](#interface-startsWithConversation) | function | ×2 | ×3 | Whether `messages` begins with the turns of `start`, by role and content. | `src/frontend/lib/chatTurn.ts:175-177` |
| [`streamChatReply`](#interface-streamChatReply) | function | ×2 | ×2 | Stream the reply to `request` into `answer`. Resolves to whether the backend completed it (`done`). | `src/frontend/lib/chatTurn.ts:94-158` |
| [`ChatHistoryEntry`](#interface-ChatHistoryEntry) | type | ×1 | ×1 |  | `src/frontend/lib/chatTurn.ts:20` |
| [`isSameConversation`](#interface-isSameConversation) | function | ×1 | ×2 | Whether both hold the same turns, by role and content. | `src/frontend/lib/chatTurn.ts:180-182` |
| [`ChatReplyHandlers`](#interface-ChatReplyHandlers) | interface | ×0 | ×0 |  | `src/frontend/lib/chatTurn.ts:70-78` |
| [`ChatTarget`](#interface-ChatTarget) | interface | ×0 | ×0 | Where and as what a chat is saved. | `src/frontend/lib/chatTurn.ts:164` |
| [`ReplyTextSink`](#interface-ReplyTextSink) | interface | ×0 | ×0 | Takes the reply's text as it streams; the desktop paces it, by default it lands at once. | `src/frontend/lib/chatTurn.ts:62-68` |

<a id="interface-buildHistory"></a>

**`buildHistory`** · `src/frontend/lib/chatTurn.ts:47-59` · function · ×3 files · ×3 uses

```ts
export function buildHistory(messages: Message[]): ChatHistoryEntry[]
```

The prior messages as the model reads them: hidden attachment text before user turns, answers without their reasoning,
the source of the latest mind map, diagram and plot after the turn that drew it. An answer of nothing but reasoning is
left out.

<a id="interface-ChatBase"></a>

**`ChatBase`** · `src/frontend/lib/chatTurn.ts:161` · interface · ×2 files · ×6 uses

```ts
export interface ChatBase
```

The chat as this client last read or saved it.

<a id="interface-ChatContinuedElsewhere"></a>

**`ChatContinuedElsewhere`** · `src/frontend/lib/chatTurn.ts:167-172` · class · ×2 files · ×2 uses

```ts
export class ChatContinuedElsewhere extends Error
```

The stored chat was continued elsewhere and `messages` changes what was there: nothing was written.

<a id="interface-saveOverBase"></a>

**`saveOverBase`** · `src/frontend/lib/chatTurn.ts:202-219` · function · ×2 files · ×2 uses

```ts
export async function saveOverBase(target: ChatTarget, base: ChatBase, messages: Message[]): Promise<ChatBase>
```

Save `messages`, which this client made from `base`. Resolves to what the file holds now, the next save's base.

- Turns an earlier save of this client stored, its answer lost, are not added again
- Continued elsewhere: added messages go behind the stored ones, any other change rejects with `ChatContinuedElsewhere`
- Rejects with the read's `ApiError` when the file is gone, and with the last 412 when the chat keeps changing

<a id="interface-startsWithConversation"></a>

**`startsWithConversation`** · `src/frontend/lib/chatTurn.ts:175-177` · function · ×2 files · ×3 uses

```ts
export function startsWithConversation(messages: Message[], start: Message[]): boolean
```

Whether `messages` begins with the turns of `start`, by role and content.

<a id="interface-streamChatReply"></a>

**`streamChatReply`** · `src/frontend/lib/chatTurn.ts:94-158` · function · ×2 files · ×2 uses

```ts
export async function streamChatReply(request: ChatRequest, answer: Message, handlers: ChatReplyHandlers): Promise<boolean>
```

Stream the reply to `request` into `answer`. Resolves to whether the backend completed it (`done`).

- An abort keeps what streamed; an error event or a transport failure is appended to the answer as its last text,
  also when the model was still reasoning

<a id="interface-ChatHistoryEntry"></a>

**`ChatHistoryEntry`** · `src/frontend/lib/chatTurn.ts:20` · type · ×1 files · ×1 uses

```ts
export type ChatHistoryEntry
```

<a id="interface-isSameConversation"></a>

**`isSameConversation`** · `src/frontend/lib/chatTurn.ts:180-182` · function · ×1 files · ×2 uses

```ts
export function isSameConversation(left: Message[], right: Message[]): boolean
```

Whether both hold the same turns, by role and content.

<a id="interface-ChatReplyHandlers"></a>

**`ChatReplyHandlers`** · `src/frontend/lib/chatTurn.ts:70-78` · interface · ×0 files · ×0 uses

```ts
export interface ChatReplyHandlers
```

<a id="interface-ChatTarget"></a>

**`ChatTarget`** · `src/frontend/lib/chatTurn.ts:164` · interface · ×0 files · ×0 uses

```ts
export interface ChatTarget
```

Where and as what a chat is saved.

<a id="interface-ReplyTextSink"></a>

**`ReplyTextSink`** · `src/frontend/lib/chatTurn.ts:62-68` · interface · ×0 files · ×0 uses

```ts
export interface ReplyTextSink
```

Takes the reply's text as it streams; the desktop paces it, by default it lands at once.
