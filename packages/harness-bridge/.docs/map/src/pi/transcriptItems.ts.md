# `src/pi/transcriptItems.ts`

The one mapping of a Pi conversation to turns, transcript items, turn results and images, for stored and live paths.

Conversation is fed entries of the active branch (stored) or finished messages (live) and answers the same items and ids for the same inputs. Turn boundaries come from engine records in the file (turn marker, steer mark, injected-context custom_message) or, for a terminal Pi's turn, from a user message's own entry id. A tool result's `nestedCalls` record (a codemode script's calls) gives nested tool_call / tool_result items with parentCallId, so the live path shows them when the script's result message ends.

Consumes:
- sessionFile.ts entries and messages
- ids.ts item and image ids, nested call item ids
- contextEdits.ts for pi-context-prune records
- structuredOutput.ts for output requests

Provides:
- Conversation (items, turns(), contextTokens(), image(), addEntry/addMessage/previewMessage/startTurn/noteSteer)
- readConversation(session, branch)
- transcriptPage(items, {cursor, limit}): cursor = decimal offset
- TURN_MARKER_TYPE, STEER_MARK_TYPE, INJECTED_CONTEXT_TYPE, TURN_HANDLED_TYPE (catalogue.ts imports the marker and handled types), TURN_LEFT_WITHOUT_END, TURN_HANDLED_WITHOUT_RUN
- addUsage, contextTokensOf, messageAt

Invariants:
- item ids carry no Pi entry id: <turnKey>/<position>[/<block>] for messages and blocks, <turnKey>/call:<id> and <turnKey>/result:<id> for nested calls
- nested call items take no message position: every other item id is the same with or without a `nestedCalls` record
- nested items lie before the carrying message's tool_result item, in record order, with its turn and at; parentCallId = the record id without its last /<n> segment, or the carrying tool result's toolCallId when the id holds no `/`
- a nested record gives a tool_result item unless `unfinished`: output empty for ok, the kept error text (or empty) for error; input null when Pi kept only argumentsBytes
- every compaction entry resets context tokens to 0 until the next counting assistant message
- system and bashExecution messages and entries other than message, custom_message, custom, compaction give no item
- the whole active branch is shown: nothing before a compaction is dropped
- a turn-handled record ends a turn without an assistant message as TURN_HANDLED_WITHOUT_RUN (completed, zero tokens, costUsd null); a marker alone leaves the turn without an end

Facts:
- contextTokensOf and isContextCounting restate Pi's calculateContextTokens and the private getAssistantUsage (compaction/compaction.ts:140-161)
- a user message that opens a terminal turn needs its entry id, so the live path cannot add it without one
- a turn's TurnUsage sums assistant usage and each toolResult message's `usage` once (#commit); only assistant usage sets context tokens
- a toolResult's `details` is never read
- a `system` message and a `custom` entry that is no engine record take no position; any `custom_message`, even one that gives no item, increments the turn's messageCount and so shifts later positions

## Directory

- [`src/pi/`](../pi.md)

## Imports

- [`src/pi/contextEdits.ts`](contextEdits.ts.md)
- [`src/pi/ids.ts`](ids.ts.md)
- [`src/pi/sessionFile.ts`](sessionFile.ts.md)
- [`src/pi/structuredOutput.ts`](structuredOutput.ts.md)

## Imported by

- [`src/pi/catalogue.ts`](catalogue.ts.md)
- [`src/pi/service/checkpoints.ts`](service/checkpoints.ts.md)
- [`src/pi/service/fork.ts`](service/fork.ts.md)
- [`src/pi/service/injectedContext.ts`](service/injectedContext.ts.md)
- [`src/pi/service/lifecycle.ts`](service/lifecycle.ts.md)
- [`src/pi/service/liveSession.ts`](service/liveSession.ts.md)
- [`src/pi/service/runUsage.ts`](service/runUsage.ts.md)
- [`src/pi/service/sessions.ts`](service/sessions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TURN_MARKER_TYPE`](#interface-TURN_MARKER_TYPE) | constant | ×4 | ×4 |  | `src/pi/transcriptItems.ts:77` |
| [`TURN_LEFT_WITHOUT_END`](#interface-TURN_LEFT_WITHOUT_END) | constant | ×3 | ×3 | The result of a turn without an end that no process runs any more. | `src/pi/transcriptItems.ts:89-93` |
| [`readConversation`](#interface-readConversation) | function | ×3 | ×5 | The conversation of a session file's active branch, root first. | `src/pi/transcriptItems.ts:377-387` |
| [`Conversation`](#interface-Conversation) | class | ×2 | ×4 | A session's conversation fed message by message: its turns, items, context tokens and images. | `src/pi/transcriptItems.ts:122-374` |
| [`INJECTED_CONTEXT_TYPE`](#interface-INJECTED_CONTEXT_TYPE) | constant | ×1 | ×1 |  | `src/pi/transcriptItems.ts:79` |
| [`TURN_HANDLED_TYPE`](#interface-TURN_HANDLED_TYPE) | constant | ×1 | ×1 |  | `src/pi/transcriptItems.ts:80` |
| [`TURN_HANDLED_WITHOUT_RUN`](#interface-TURN_HANDLED_WITHOUT_RUN) | constant | ×1 | ×1 | The result of a turn whose message Pi handled without a run: nothing ran, so nothing was used. | `src/pi/transcriptItems.ts:83-86` |
| [`addUsage`](#interface-addUsage) | function | ×1 | ×3 | Adds one message's Pi `usage` (an assistant's, or what a tool used) to `sum`, as a turn's result sums it. | `src/pi/transcriptItems.ts:471-478` |
| [`contextTokensOf`](#interface-contextTokensOf) | function | ×1 | ×1 | The context size a message's usage stands for, as Pi computes it. | `src/pi/transcriptItems.ts:487-489` |
| [`messageAt`](#interface-messageAt) | function | ×1 | ×2 | The `at` of a message's items: its own `timestamp` as ISO 8601. | `src/pi/transcriptItems.ts:390-392` |
| [`transcriptPage`](#interface-transcriptPage) | function | ×1 | ×1 | One page of `items`; a `Cursor` is the decimal offset of the page's first item. | `src/pi/transcriptItems.ts:395-404` |
| [`STEER_MARK_TYPE`](#interface-STEER_MARK_TYPE) | constant | ×0 | ×0 |  | `src/pi/transcriptItems.ts:78` |
| [`Turn`](#interface-Turn) | type | ×0 | ×0 | `result`: `undefined` while the turn has no end in the conversation. | `src/pi/transcriptItems.ts:98` |

<a id="interface-TURN_MARKER_TYPE"></a>

**`TURN_MARKER_TYPE`** · `src/pi/transcriptItems.ts:77` · constant · ×4 files · ×4 uses

```ts
export const TURN_MARKER_TYPE
```

<a id="interface-TURN_LEFT_WITHOUT_END"></a>

**`TURN_LEFT_WITHOUT_END`** · `src/pi/transcriptItems.ts:89-93` · constant · ×3 files · ×3 uses

```ts
export const TURN_LEFT_WITHOUT_END: TurnResult
```

The result of a turn without an end that no process runs any more.

<a id="interface-readConversation"></a>

**`readConversation`** · `src/pi/transcriptItems.ts:377-387` · function · ×3 files · ×5 uses

```ts
export function readConversation(session: SessionId, branch: readonly PiEntry[]): Conversation
```

The conversation of a session file's active branch, root first.

<a id="interface-Conversation"></a>

**`Conversation`** · `src/pi/transcriptItems.ts:122-374` · class · ×2 files · ×4 uses

```ts
export class Conversation
```

A session's conversation fed message by message: its turns, items, context tokens and images.

<a id="interface-INJECTED_CONTEXT_TYPE"></a>

**`INJECTED_CONTEXT_TYPE`** · `src/pi/transcriptItems.ts:79` · constant · ×1 files · ×1 uses

```ts
export const INJECTED_CONTEXT_TYPE
```

<a id="interface-TURN_HANDLED_TYPE"></a>

**`TURN_HANDLED_TYPE`** · `src/pi/transcriptItems.ts:80` · constant · ×1 files · ×1 uses

```ts
export const TURN_HANDLED_TYPE
```

<a id="interface-TURN_HANDLED_WITHOUT_RUN"></a>

**`TURN_HANDLED_WITHOUT_RUN`** · `src/pi/transcriptItems.ts:83-86` · constant · ×1 files · ×1 uses

```ts
export const TURN_HANDLED_WITHOUT_RUN: TurnResult
```

The result of a turn whose message Pi handled without a run: nothing ran, so nothing was used.

<a id="interface-addUsage"></a>

**`addUsage`** · `src/pi/transcriptItems.ts:471-478` · function · ×1 files · ×3 uses

```ts
export function addUsage(sum: TurnUsage, usage: PiUsage): void
```

Adds one message's Pi `usage` (an assistant's, or what a tool used) to `sum`, as a turn's result sums it.

<a id="interface-contextTokensOf"></a>

**`contextTokensOf`** · `src/pi/transcriptItems.ts:487-489` · function · ×1 files · ×1 uses

```ts
export function contextTokensOf(usage: PiUsage): number
```

The context size a message's usage stands for, as Pi computes it.

<a id="interface-messageAt"></a>

**`messageAt`** · `src/pi/transcriptItems.ts:390-392` · function · ×1 files · ×2 uses

```ts
export function messageAt(message: PiMessage): string
```

The `at` of a message's items: its own `timestamp` as ISO 8601.

<a id="interface-transcriptPage"></a>

**`transcriptPage`** · `src/pi/transcriptItems.ts:395-404` · function · ×1 files · ×1 uses

```ts
export function transcriptPage(
  items: readonly TranscriptItem[],
  opts: { cursor?: Cursor; limit?: number } = {},
): Page<TranscriptItem>
```

One page of `items`; a `Cursor` is the decimal offset of the page's first item.

<a id="interface-STEER_MARK_TYPE"></a>

**`STEER_MARK_TYPE`** · `src/pi/transcriptItems.ts:78` · constant · ×0 files · ×0 uses

```ts
export const STEER_MARK_TYPE
```

<a id="interface-Turn"></a>

**`Turn`** · `src/pi/transcriptItems.ts:98` · type · ×0 files · ×0 uses

```ts
export type Turn
```

`result`: `undefined` while the turn has no end in the conversation.
