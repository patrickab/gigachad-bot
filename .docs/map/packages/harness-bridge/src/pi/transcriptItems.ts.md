# `packages/harness-bridge/src/pi/transcriptItems.ts`

The one mapping of a Pi conversation to turns and transcript items, shared by the stored path (a session file's active…

## Directory

- [`packages/harness-bridge/src/pi/`](../pi.md)

## Imports

- [`packages/harness-bridge/src/pi/contextEdits.ts`](contextEdits.ts.md)
- [`packages/harness-bridge/src/pi/ids.ts`](ids.ts.md)
- [`packages/harness-bridge/src/pi/sessionFile.ts`](sessionFile.ts.md)
- [`packages/harness-bridge/src/pi/structuredOutput.ts`](structuredOutput.ts.md)
- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/pi/catalogue.ts`](catalogue.ts.md)
- [`packages/harness-bridge/src/pi/service/checkpoints.ts`](service/checkpoints.ts.md)
- [`packages/harness-bridge/src/pi/service/fork.ts`](service/fork.ts.md)
- [`packages/harness-bridge/src/pi/service/injectedContext.ts`](service/injectedContext.ts.md)
- [`packages/harness-bridge/src/pi/service/lifecycle.ts`](service/lifecycle.ts.md)
- [`packages/harness-bridge/src/pi/service/liveSession.ts`](service/liveSession.ts.md)
- [`packages/harness-bridge/src/pi/service/runUsage.ts`](service/runUsage.ts.md)
- [`packages/harness-bridge/src/pi/service/sessions.ts`](service/sessions.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TURN_MARKER_TYPE`](#interface-TURN_MARKER_TYPE) | constant | ×4 | ×4 |  | `packages/harness-bridge/src/pi/transcriptItems.ts:77` |
| [`TURN_LEFT_WITHOUT_END`](#interface-TURN_LEFT_WITHOUT_END) | constant | ×3 | ×3 | The result of a turn without an end that no process runs any more. | `packages/harness-bridge/src/pi/transcriptItems.ts:89-93` |
| [`readConversation`](#interface-readConversation) | function | ×3 | ×5 | The conversation of a session file's active branch, root first. | `packages/harness-bridge/src/pi/transcriptItems.ts:377-387` |
| [`Conversation`](#interface-Conversation) | class | ×2 | ×4 | A session's conversation fed message by message: its turns, items, context tokens and images. | `packages/harness-bridge/src/pi/transcriptItems.ts:122-374` |
| [`INJECTED_CONTEXT_TYPE`](#interface-INJECTED_CONTEXT_TYPE) | constant | ×1 | ×1 |  | `packages/harness-bridge/src/pi/transcriptItems.ts:79` |
| [`TURN_HANDLED_TYPE`](#interface-TURN_HANDLED_TYPE) | constant | ×1 | ×1 |  | `packages/harness-bridge/src/pi/transcriptItems.ts:80` |
| [`TURN_HANDLED_WITHOUT_RUN`](#interface-TURN_HANDLED_WITHOUT_RUN) | constant | ×1 | ×1 | The result of a turn whose message Pi handled without a run: nothing ran, so nothing was used. | `packages/harness-bridge/src/pi/transcriptItems.ts:83-86` |
| [`addUsage`](#interface-addUsage) | function | ×1 | ×3 | Adds one message's Pi `usage` (an assistant's, or what a tool used) to `sum`, as a turn's result sums it. | `packages/harness-bridge/src/pi/transcriptItems.ts:467-474` |
| [`contextTokensOf`](#interface-contextTokensOf) | function | ×1 | ×1 | The context size a message's usage stands for, as Pi computes it. | `packages/harness-bridge/src/pi/transcriptItems.ts:483-485` |
| [`messageAt`](#interface-messageAt) | function | ×1 | ×2 | The `at` of a message's items: its own `timestamp` as ISO 8601. | `packages/harness-bridge/src/pi/transcriptItems.ts:390-392` |
| [`transcriptPage`](#interface-transcriptPage) | function | ×1 | ×1 | One page of `items`; a `Cursor` is the decimal offset of the page's first item. | `packages/harness-bridge/src/pi/transcriptItems.ts:395-400` |
| [`STEER_MARK_TYPE`](#interface-STEER_MARK_TYPE) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/pi/transcriptItems.ts:78` |
| [`Turn`](#interface-Turn) | type | ×0 | ×0 | `result`: `undefined` while the turn has no end in the conversation. | `packages/harness-bridge/src/pi/transcriptItems.ts:98` |

<a id="interface-TURN_MARKER_TYPE"></a>

**`TURN_MARKER_TYPE`** · `packages/harness-bridge/src/pi/transcriptItems.ts:77` · constant · ×4 files · ×4 uses

```ts
export const TURN_MARKER_TYPE
```

<a id="interface-TURN_LEFT_WITHOUT_END"></a>

**`TURN_LEFT_WITHOUT_END`** · `packages/harness-bridge/src/pi/transcriptItems.ts:89-93` · constant · ×3 files · ×3 uses

```ts
export const TURN_LEFT_WITHOUT_END: TurnResult
```

The result of a turn without an end that no process runs any more.

<a id="interface-readConversation"></a>

**`readConversation`** · `packages/harness-bridge/src/pi/transcriptItems.ts:377-387` · function · ×3 files · ×5 uses

```ts
export function readConversation(session: SessionId, branch: readonly PiEntry[]): Conversation
```

The conversation of a session file's active branch, root first.

<a id="interface-Conversation"></a>

**`Conversation`** · `packages/harness-bridge/src/pi/transcriptItems.ts:122-374` · class · ×2 files · ×4 uses

```ts
export class Conversation
```

A session's conversation fed message by message: its turns, items, context tokens and images.

<a id="interface-INJECTED_CONTEXT_TYPE"></a>

**`INJECTED_CONTEXT_TYPE`** · `packages/harness-bridge/src/pi/transcriptItems.ts:79` · constant · ×1 files · ×1 uses

```ts
export const INJECTED_CONTEXT_TYPE
```

<a id="interface-TURN_HANDLED_TYPE"></a>

**`TURN_HANDLED_TYPE`** · `packages/harness-bridge/src/pi/transcriptItems.ts:80` · constant · ×1 files · ×1 uses

```ts
export const TURN_HANDLED_TYPE
```

<a id="interface-TURN_HANDLED_WITHOUT_RUN"></a>

**`TURN_HANDLED_WITHOUT_RUN`** · `packages/harness-bridge/src/pi/transcriptItems.ts:83-86` · constant · ×1 files · ×1 uses

```ts
export const TURN_HANDLED_WITHOUT_RUN: TurnResult
```

The result of a turn whose message Pi handled without a run: nothing ran, so nothing was used.

<a id="interface-addUsage"></a>

**`addUsage`** · `packages/harness-bridge/src/pi/transcriptItems.ts:467-474` · function · ×1 files · ×3 uses

```ts
export function addUsage(sum: TurnUsage, usage: PiUsage): void
```

Adds one message's Pi `usage` (an assistant's, or what a tool used) to `sum`, as a turn's result sums it.

<a id="interface-contextTokensOf"></a>

**`contextTokensOf`** · `packages/harness-bridge/src/pi/transcriptItems.ts:483-485` · function · ×1 files · ×1 uses

```ts
export function contextTokensOf(usage: PiUsage): number
```

The context size a message's usage stands for, as Pi computes it.

<a id="interface-messageAt"></a>

**`messageAt`** · `packages/harness-bridge/src/pi/transcriptItems.ts:390-392` · function · ×1 files · ×2 uses

```ts
export function messageAt(message: PiMessage): string
```

The `at` of a message's items: its own `timestamp` as ISO 8601.

<a id="interface-transcriptPage"></a>

**`transcriptPage`** · `packages/harness-bridge/src/pi/transcriptItems.ts:395-400` · function · ×1 files · ×1 uses

```ts
export function transcriptPage(
  items: readonly TranscriptItem[],
  opts: { cursor?: Cursor; limit?: number } = {},
): Page<TranscriptItem>
```

One page of `items`; a `Cursor` is the decimal offset of the page's first item.

<a id="interface-STEER_MARK_TYPE"></a>

**`STEER_MARK_TYPE`** · `packages/harness-bridge/src/pi/transcriptItems.ts:78` · constant · ×0 files · ×0 uses

```ts
export const STEER_MARK_TYPE
```

<a id="interface-Turn"></a>

**`Turn`** · `packages/harness-bridge/src/pi/transcriptItems.ts:98` · type · ×0 files · ×0 uses

```ts
export type Turn
```

`result`: `undefined` while the turn has no end in the conversation.
