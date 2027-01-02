# `src/frontend/lib/chatTurn.ts`

Runs one turn of the plain chat: builds the model's history, streams the reply, and saves without losing others' turns.

It is the part of a chat turn without any user interface, shared by the desktop chat, the phone's chat and the small assistant side panels. It covers retrying a dead connection, folding stream events into the answer and closing off unfinished tool calls. Its guarded save keeps turns another device stored since this client last read or saved the chat.

Consumes:
- The data layer's chat stream, its event decoding and its connection pools
- The backend's guarded chat save, which answers 412 when the stored chat no longer has the expected revision
- Tool-call payloads, to find the source of a mind map, Mermaid diagram or plot

Provides:
- A question as the model reads it: hidden attachment text first, and a request for a review when there are only attachments
- The prior messages as the model reads them: questions as they were sent, answers without their reasoning
- The source of the conversation's latest mind map, Mermaid diagram and plot script after the turn that drew it, so the model can revise it
- Whether the backend completed the reply; streaming failures are not thrown
- A failed or cut-off reply has its reason in the answer's `failure`, beside the text that arrived; an aborted one has none
- The pacing of streamed text for the side panels and the image-to-LaTeX stream: at most one update per 60 ms, a pending one runs on demand
- A save over a chat continued elsewhere that puts added turns behind the stored ones and rejects a change to earlier turns with `ChatContinuedElsewhere`
- Such a save keeps a grown answer and this client's changed attachments in their place, as long as the stored chat still starts with the base; where this client changed nothing of a message the stored copy stays
- The rule which copy of an earlier message wins: a re-read text of a live reference (an attachment with `vaultPath`) is no change by the user, so the other device's change goes before it
- Added turns an earlier save already stored, its answer lost, are not added again when the stored chat continues the base and the saved messages continue the stored chat
- The comparisons of messages and conversations by which desktop and phone saves and re-reads match this client's turns against stored ones

Invariants:
- Every exit settles tool calls still running, so a saved chat never reloads with a spinner
- A stream is sent again only when it died before its first event, at most twice, each time over a fresh connection pool
- Whether a save fits a chat continued elsewhere is decided here from the base the caller last read or saved
- An answer's `failure` is not sent to the model

Facts:
- The answer message is mutated in place, so callers have to publish copies when told it changed
- An abort is recognised only as an `Error` named `AbortError`; jsdom's DOMException is not an `Error`, so tests must fake an abort with one
- An answer counts as continued when a later one starts with its text and the earlier one has no failure, as an answer is saved before its reply is complete
- Comparing for equality also takes in each attachment's name, active flag and text and the number of tool calls; attachment URLs are left out, as loading a chat rewrites them
- The start-of-conversation comparison looks at role, content and failure only, so changed attachments do not break it
- The transport repeats a save whose answer was lost, so a refused save is also compared with what was last sent; without that, merged turns would be added twice
- Behind a stored chat that does not start with the base only the added turns go, so turns another device removed do not come back; the caller's grown answers and attachment changes to base turns are then dropped
- A save that lands, loses its answer and is followed by another device's turn before this client's next save adds its turn twice: accepted, no guard
- A chat deleted meanwhile is not recreated: the read's 404 reaches the caller
- The backend keeps the stored messages when a save sends none, yet the save answers the empty list it was given
- Text can be paced by a sink the caller supplies; held text is flushed at once on a failure or abort, but played out to its end on `done`
- A stream that ends without `done` or `error` resolves to not completed and sets a cut-off failure
- Older pictures of a kind are left out of the history; a plot without a script adds nothing, so an earlier script stays the latest
- An assistant message with neither answer text nor a latest picture source is left out of the history
- Only network-type failures (TypeError) make a stream start again, except a request the transport already repeated without an answer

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
- [`src/frontend/features/chat/attachments.ts`](../features/chat/attachments.ts.md)
- [`src/frontend/features/chat/chatStore.ts`](../features/chat/chatStore.ts.md)
- [`src/frontend/features/chat/tokenPacer.ts`](../features/chat/tokenPacer.ts.md)
- [`src/frontend/features/chat/useChatPersistence.ts`](../features/chat/useChatPersistence.ts.md)
- [`src/frontend/features/chat/useChatTurns.ts`](../features/chat/useChatTurns.ts.md)
- [`src/frontend/features/editor/useOcrStream.ts`](../features/editor/useOcrStream.ts.md)
- [`src/frontend/features/mobile/chat/useChatSession.ts`](../features/mobile/chat/useChatSession.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`buildHistory`](#interface-buildHistory) | function | ×3 | ×3 | The prior messages as the model reads them: questions as they were sent, answers without their reasoning and failure… | `src/frontend/lib/chatTurn.ts:50-61` |
| [`streamChatReply`](#interface-streamChatReply) | function | ×3 | ×3 | Stream the reply to `request` into `answer`. Resolves to whether the backend completed it. A reply that failed or was… | `src/frontend/lib/chatTurn.ts:113-173` |
| [`ChatBase`](#interface-ChatBase) | interface | ×2 | ×6 | The chat as this client last read or saved it. | `src/frontend/lib/chatTurn.ts:176` |
| [`ChatContinuedElsewhere`](#interface-ChatContinuedElsewhere) | class | ×2 | ×2 | The stored chat was continued elsewhere and `messages` changes what was there: nothing was written. | `src/frontend/lib/chatTurn.ts:181-186` |
| [`createFlush`](#interface-createFlush) | function | ×2 | ×2 | Paces `onFlush`: `schedule` asks for a call soon, `final` runs a pending one at once. | `src/frontend/lib/chatTurn.ts:83-99` |
| [`saveOverBase`](#interface-saveOverBase) | function | ×2 | ×2 | Save `messages`, which this client made from `base`. Resolves to what the file holds now, the next save's base. | `src/frontend/lib/chatTurn.ts:259-276` |
| [`startsWithConversation`](#interface-startsWithConversation) | function | ×2 | ×4 | Compares role, content and failure only; an answer in `messages` may have grown from the one in `start`. | `src/frontend/lib/chatTurn.ts:224-227` |
| [`ChatHistoryEntry`](#interface-ChatHistoryEntry) | type | ×1 | ×1 |  | `src/frontend/lib/chatTurn.ts:18` |
| [`ReplyTextSink`](#interface-ReplyTextSink) | interface | ×1 | ×1 | Takes the reply's text as it streams and hands it over at its own pace. | `src/frontend/lib/chatTurn.ts:64-70` |
| [`composeUserMessage`](#interface-composeUserMessage) | function | ×1 | ×1 | A question as the model reads it; one of nothing but attachments asks for their review. | `src/frontend/lib/chatTurn.ts:41-44` |
| [`isSameConversation`](#interface-isSameConversation) | function | ×1 | ×3 | Compares role, content, failure, attachments and the number of tool calls. | `src/frontend/lib/chatTurn.ts:230-232` |
| [`isTheirCopyKept`](#interface-isTheirCopyKept) | function | ×1 | ×1 | Whether another device's copy `theirs` of the message `base` goes before this client's copy `mine`: this user changed… | `src/frontend/lib/chatTurn.ts:217-221` |
| [`isUnchanged`](#interface-isUnchanged) | function | ×1 | ×1 | Compares role, content, failure, attachments and the number of tool calls. | `src/frontend/lib/chatTurn.ts:204-206` |
| [`ChatReplyHandlers`](#interface-ChatReplyHandlers) | interface | ×0 | ×0 |  | `src/frontend/lib/chatTurn.ts:72-80` |
| [`ChatTarget`](#interface-ChatTarget) | interface | ×0 | ×0 |  | `src/frontend/lib/chatTurn.ts:178` |

<a id="interface-buildHistory"></a>

**`buildHistory`** · `src/frontend/lib/chatTurn.ts:50-61` · function · ×3 files · ×3 uses

```ts
export function buildHistory(messages: Message[]): ChatHistoryEntry[]
```

The prior messages as the model reads them: questions as they were sent, answers without their reasoning and failure but with
the source of the latest mind map, diagram and plot. An answer of nothing but reasoning is left out.

<a id="interface-streamChatReply"></a>

**`streamChatReply`** · `src/frontend/lib/chatTurn.ts:113-173` · function · ×3 files · ×3 uses

```ts
export async function streamChatReply(request: ChatRequest, answer: Message, handlers: ChatReplyHandlers): Promise<boolean>
```

Stream the reply to `request` into `answer`. Resolves to whether the backend completed it. A reply that failed or was cut
off has its `failure` set, an aborted one has none; both keep what streamed. No tool call is left running.

<a id="interface-ChatBase"></a>

**`ChatBase`** · `src/frontend/lib/chatTurn.ts:176` · interface · ×2 files · ×6 uses

```ts
export interface ChatBase
```

The chat as this client last read or saved it.

<a id="interface-ChatContinuedElsewhere"></a>

**`ChatContinuedElsewhere`** · `src/frontend/lib/chatTurn.ts:181-186` · class · ×2 files · ×2 uses

```ts
export class ChatContinuedElsewhere extends Error
```

The stored chat was continued elsewhere and `messages` changes what was there: nothing was written.

<a id="interface-createFlush"></a>

**`createFlush`** · `src/frontend/lib/chatTurn.ts:83-99` · function · ×2 files · ×2 uses

```ts
export function createFlush(onFlush: () => void)
```

Paces `onFlush`: `schedule` asks for a call soon, `final` runs a pending one at once.

<a id="interface-saveOverBase"></a>

**`saveOverBase`** · `src/frontend/lib/chatTurn.ts:259-276` · function · ×2 files · ×2 uses

```ts
export async function saveOverBase(target: ChatTarget, base: ChatBase, messages: Message[]): Promise<ChatBase>
```

Save `messages`, which this client made from `base`. Resolves to what the file holds now, the next save's base.

- Turns an earlier save of this client stored, its answer lost, are not added again
- Continued elsewhere: added messages go behind the stored ones, a grown answer and changed attachments stay in their
  place, any other change rejects with `ChatContinuedElsewhere`
- Rejects with the read's `ApiError` when the file is gone, and with the last 412 when the chat keeps changing

<a id="interface-startsWithConversation"></a>

**`startsWithConversation`** · `src/frontend/lib/chatTurn.ts:224-227` · function · ×2 files · ×4 uses

```ts
export function startsWithConversation(messages: Message[], start: Message[]): boolean
```

Compares role, content and failure only; an answer in `messages` may have grown from the one in `start`.

<a id="interface-ChatHistoryEntry"></a>

**`ChatHistoryEntry`** · `src/frontend/lib/chatTurn.ts:18` · type · ×1 files · ×1 uses

```ts
export type ChatHistoryEntry
```

<a id="interface-ReplyTextSink"></a>

**`ReplyTextSink`** · `src/frontend/lib/chatTurn.ts:64-70` · interface · ×1 files · ×1 uses

```ts
export interface ReplyTextSink
```

Takes the reply's text as it streams and hands it over at its own pace.

<a id="interface-composeUserMessage"></a>

**`composeUserMessage`** · `src/frontend/lib/chatTurn.ts:41-44` · function · ×1 files · ×1 uses

```ts
export function composeUserMessage(text: string, hiddenContent = ""): string
```

A question as the model reads it; one of nothing but attachments asks for their review.

<a id="interface-isSameConversation"></a>

**`isSameConversation`** · `src/frontend/lib/chatTurn.ts:230-232` · function · ×1 files · ×3 uses

```ts
export function isSameConversation(left: Message[], right: Message[]): boolean
```

Compares role, content, failure, attachments and the number of tool calls.

<a id="interface-isTheirCopyKept"></a>

**`isTheirCopyKept`** · `src/frontend/lib/chatTurn.ts:217-221` · function · ×1 files · ×1 uses

```ts
export function isTheirCopyKept(theirs: Message, base: Message, mine: Message): boolean
```

Whether another device's copy `theirs` of the message `base` goes before this client's copy `mine`: this user changed
nothing. The re-read text of a live reference is no change by the user, yet stays when they changed nothing else either.

<a id="interface-isUnchanged"></a>

**`isUnchanged`** · `src/frontend/lib/chatTurn.ts:204-206` · function · ×1 files · ×1 uses

```ts
export function isUnchanged(left: Message, right: Message): boolean
```

Compares role, content, failure, attachments and the number of tool calls.

<a id="interface-ChatReplyHandlers"></a>

**`ChatReplyHandlers`** · `src/frontend/lib/chatTurn.ts:72-80` · interface · ×0 files · ×0 uses

```ts
export interface ChatReplyHandlers
```

<a id="interface-ChatTarget"></a>

**`ChatTarget`** · `src/frontend/lib/chatTurn.ts:178` · interface · ×0 files · ×0 uses

```ts
export interface ChatTarget
```
