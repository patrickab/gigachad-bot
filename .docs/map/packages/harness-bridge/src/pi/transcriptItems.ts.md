# `packages/harness-bridge/src/pi/transcriptItems.ts`

Turns a Pi conversation into turns, transcript items and model requests, alike for stored files and live streaming.

Consumers see a session as turns with items such as messages, tool calls and results, while Pi knows only messages and entries. The service feeds this mapping either a session file's active branch or the messages Pi streams, and both must give identical items and ids. It also tells how each turn ended, what it and each request to the model used and how full the context is.

Consumes:
- Pi's entries and messages in branch order
- The engine's marker, steer and turn-handled records, which place user messages into turns and end turns without a run
- Time as an input: each item takes the time the caller gives
- The engine's step-stop record, after which the turn's abort reads completed, and the service's turn-interrupted record
- pi-context-prune's prune note, after which the answer before it stays the turn's end

Provides:
- Turns with their results, items, context token count and image bytes of a conversation
- One model request per assistant message of a turn, with usage, cost by kind, tool call ids and outcome
- A preview of a message still streaming that changes nothing
- The fixed result of a turn handled without a run
- One rule for adding up turn usage, whose cost stays null until a part names one
- An extension's displayed custom message as a `native` item of harness `pi`, kind `custom/<customType>`, with its `content`, `details` (null when it has none) and `display`

Invariants:
- Pure: no process, socket or clock
- Live and stored paths must feed the same messages in the same order, since item ids count a turn's messages
- The record types come from `piExtension.ts`, their only home

State:
- The conversation fed so far, in memory
- The last displayed custom message before the first turn, held to open that turn with

Facts:
- How a turn ended is decided by `turnEnd.ts`, shared with `catalogue.ts`: a change of the rule belongs there
- The live path must record a model request itself once Pi stored the message, since only the entry holds when it ended
- A request whose token counts are all zero has null usage and costs: that is Pi's placeholder until the provider reports
- A custom message gives no item when it is hidden (`display` false) or is a fold, prune or injected-context record that does not resolve; inside a turn it still counts for the ids of later items
- A conversation that starts without a user message (a terminal Pi's, opened by a skill) gets its first turn from the first assistant message, with the last displayed custom message before it, keyed by the earlier one's entry id
- That opening needs the assistant message's entry id, which the service's live path does not pass for assistant messages
- Any other message before the first turn gives no item
- A `native` item names harness `pi`, not the session's harness id `pi-bare`: the web frontend's renderers match on `pi`
- Of a tool result's `details` only a text `patch` (as the item's `diff`) and a `card` that is not null reach consumers; an extension's other display data is dropped
- The live path must feed a turn marker or steer mark before the user message it places; the stored path reads all steer marks first
- A user message without a steer mark starts a terminal turn unless the turn in progress holds no message yet; it needs its entry id, which only the stored path has, and throws without it
- A turn without an end has no result here; the service reads it as running or as failed when no process runs it
- A tool result or steer after the last assistant message reopens the turn's end
- After a prune note the turn stays ended by the answer before it, unless the user steers it or the agent answers an injected context after it
- A turn sent with an output schema fails `output_invalid` or `output_missing` when its last non-blank assistant text holds no valid output
- A turn's usage also counts what its tools used; interrupted and failed turns report none
- For a custom message the caller passes the stored entry's time, since Pi stamps the entry anew when appending it
- A compaction sets the context token count to 0 until the next assistant message that counts tokens and did not fail
- A successful nested call's result has empty output, because Pi's record does not keep it
- An abort after a step-stop record reads `completed`; a turn with a schema then reads `output_missing` unless a prune note followed its answer; any other abort reads `interrupted`; a turn with a turn-interrupted record reads `interrupted` whatever its last answer
- The aborted answer Pi writes after a step-stop record counts nowhere: no item, position, model request or usage, live and from the file
- The parent of a nested call comes from its id alone: Pi promises `<parent id>/<n>` in its `docs/extensions.md`

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/pi/contextEdits.ts`](contextEdits.ts.md)
- [`packages/harness-bridge/src/pi/ids.ts`](ids.ts.md)
- [`packages/harness-bridge/src/pi/piExtension.ts`](piExtension.ts.md)
- [`packages/harness-bridge/src/pi/sessionFile.ts`](sessionFile.ts.md)
- [`packages/harness-bridge/src/pi/structuredOutput.ts`](structuredOutput.ts.md)
- [`packages/harness-bridge/src/pi/turnEnd.ts`](turnEnd.ts.md)
- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/catalogue.ts`](catalogue.ts.md)
- [`packages/harness-bridge/src/pi/service/btw.ts`](service/btw.ts.md)
- [`packages/harness-bridge/src/pi/service/checkpoints.ts`](service/checkpoints.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](service/liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/runUsage.ts`](service/runUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/search.ts`](service/search.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](service/sessions.ts.md)
- [`packages/harness-bridge/src/pi/service/turnControl.ts`](service/turnControl.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readConversation`](#interface-readConversation) | function | ×4 | ×6 | The conversation of a session file's active branch, root first. | `packages/harness-bridge/src/pi/transcriptItems.ts:412-422` |
| [`noUsage`](#interface-noUsage) | function | ×3 | ×4 |  | `packages/harness-bridge/src/pi/transcriptItems.ts:483-485` |
| [`Conversation`](#interface-Conversation) | class | ×2 | ×5 | A session's conversation, fed message by message in the order of its active branch. A turn marker or steer mark has to… | `packages/harness-bridge/src/pi/transcriptItems.ts:99-409` |
| [`TURN_INTERRUPTED_TYPE`](#interface-TURN_INTERRUPTED_TYPE) | constant | ×2 | ×2 | The record the service appends for a turn whose Pi it ended because the turn did not stop. | `packages/harness-bridge/src/pi/transcriptItems.ts:53` |
| [`addUsage`](#interface-addUsage) | function | ×2 | ×4 |  | `packages/harness-bridge/src/pi/transcriptItems.ts:521-530` |
| [`PRUNE_NOTE_TYPE`](#interface-PRUNE_NOTE_TYPE) | constant | ×1 | ×1 | The custom message pi-context-prune adds after a turn's answer, before the step that prunes. | `packages/harness-bridge/src/pi/transcriptItems.ts:51` |
| [`TURN_HANDLED_WITHOUT_RUN`](#interface-TURN_HANDLED_WITHOUT_RUN) | constant | ×1 | ×1 |  | `packages/harness-bridge/src/pi/transcriptItems.ts:55-58` |
| [`addTurnUsage`](#interface-addTurnUsage) | function | ×1 | ×1 | Adds `usage` to `sum`, whose cost stays `null` until a usage names one. | `packages/harness-bridge/src/pi/transcriptItems.ts:533-539` |
| [`contextTokensOf`](#interface-contextTokensOf) | function | ×1 | ×1 | The context size a message's usage stands for, as Pi computes it. | `packages/harness-bridge/src/pi/transcriptItems.ts:548-550` |
| [`Turn`](#interface-Turn) | type | ×0 | ×0 | `result`: `undefined` while the turn has no end in the conversation. | `packages/harness-bridge/src/pi/transcriptItems.ts:76` |

<a id="interface-readConversation"></a>

**`readConversation`** · `packages/harness-bridge/src/pi/transcriptItems.ts:412-422` · function · ×4 files · ×6 uses

```ts
export function readConversation(session: SessionId, branch: readonly PiEntry[]): Conversation
```

The conversation of a session file's active branch, root first.

<a id="interface-noUsage"></a>

**`noUsage`** · `packages/harness-bridge/src/pi/transcriptItems.ts:483-485` · function · ×3 files · ×4 uses

```ts
export function noUsage(): TurnUsage
```

<a id="interface-Conversation"></a>

**`Conversation`** · `packages/harness-bridge/src/pi/transcriptItems.ts:99-409` · class · ×2 files · ×5 uses

```ts
export class Conversation
```

A session's conversation, fed message by message in the order of its active branch. A turn marker or steer mark has
to be fed before the user message it is about.

<a id="interface-TURN_INTERRUPTED_TYPE"></a>

**`TURN_INTERRUPTED_TYPE`** · `packages/harness-bridge/src/pi/transcriptItems.ts:53` · constant · ×2 files · ×2 uses

```ts
export const TURN_INTERRUPTED_TYPE
```

The record the service appends for a turn whose Pi it ended because the turn did not stop.

<a id="interface-addUsage"></a>

**`addUsage`** · `packages/harness-bridge/src/pi/transcriptItems.ts:521-530` · function · ×2 files · ×4 uses

```ts
export function addUsage(sum: TurnUsage, usage: PiUsage): void
```

<a id="interface-PRUNE_NOTE_TYPE"></a>

**`PRUNE_NOTE_TYPE`** · `packages/harness-bridge/src/pi/transcriptItems.ts:51` · constant · ×1 files · ×1 uses

```ts
export const PRUNE_NOTE_TYPE
```

The custom message pi-context-prune adds after a turn's answer, before the step that prunes.

<a id="interface-TURN_HANDLED_WITHOUT_RUN"></a>

**`TURN_HANDLED_WITHOUT_RUN`** · `packages/harness-bridge/src/pi/transcriptItems.ts:55-58` · constant · ×1 files · ×1 uses

```ts
export const TURN_HANDLED_WITHOUT_RUN: TurnResult
```

<a id="interface-addTurnUsage"></a>

**`addTurnUsage`** · `packages/harness-bridge/src/pi/transcriptItems.ts:533-539` · function · ×1 files · ×1 uses

```ts
export function addTurnUsage(sum: TurnUsage, usage: TurnUsage): void
```

Adds `usage` to `sum`, whose cost stays `null` until a usage names one.

<a id="interface-contextTokensOf"></a>

**`contextTokensOf`** · `packages/harness-bridge/src/pi/transcriptItems.ts:548-550` · function · ×1 files · ×1 uses

```ts
export function contextTokensOf(usage: PiUsage): number
```

The context size a message's usage stands for, as Pi computes it.

<a id="interface-Turn"></a>

**`Turn`** · `packages/harness-bridge/src/pi/transcriptItems.ts:76` · type · ×0 files · ×0 uses

```ts
export type Turn
```

`result`: `undefined` while the turn has no end in the conversation.
