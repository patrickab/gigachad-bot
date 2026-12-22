# `packages/harness-bridge/src/t3/events.ts`

Live, resumable events on the t3 fork: scope `{ session }` follows the thread's `orchestration.subscribeThread` stream,…

## Directory

- [`packages/harness-bridge/src/t3/`](../t3.md)

## Imports

- [`packages/harness-bridge/src/t3/contextEdits.ts`](contextEdits.ts.md)
- [`packages/harness-bridge/src/t3/contextUsage.ts`](contextUsage.ts.md)
- [`packages/harness-bridge/src/t3/dialogs.ts`](dialogs.ts.md)
- [`packages/harness-bridge/src/t3/errors.ts`](errors.ts.md)
- [`packages/harness-bridge/src/t3/mapping.ts`](mapping.ts.md)
- [`packages/harness-bridge/src/t3/pendingMessages.ts`](pendingMessages.ts.md)
- [`packages/harness-bridge/src/t3/piToolHooks.ts`](piToolHooks.ts.md)
- [`packages/harness-bridge/src/t3/statusItems.ts`](statusItems.ts.md)
- [`packages/harness-bridge/src/t3/threadRuns.ts`](threadRuns.ts.md)
- [`packages/harness-bridge/src/t3/transcript.ts`](transcript.ts.md)
- [`packages/harness-bridge/src/t3/transcriptItems.ts`](transcriptItems.ts.md)
- [`packages/harness-bridge/src/t3/wire.ts`](wire.ts.md)
- [`packages/harness-bridge/src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`packages/harness-bridge/src/t3/engine.ts`](engine.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `packages/harness-bridge/src/t3/events.ts:135` |
| [`EventBody`](#interface-EventBody) | type | ×0 | ×0 | A contract event before the cursor, session and time of its stream value are attached. | `packages/harness-bridge/src/t3/events.ts:195` |
| [`ThreadState`](#interface-ThreadState) | type | ×0 | ×0 | What the session scope's events are derived from: the thread record, its runs, run attempts and provider turns by id,… | `packages/harness-bridge/src/t3/events.ts:239-252` |
| [`events`](#interface-events) | function | ×0 | ×0 |  | `packages/harness-bridge/src/t3/events.ts:272-283` |
| [`threadValueEvents`](#interface-threadValueEvents) | function | ×0 | ×0 | The contract events one thread stream value makes, in order; updates `state` to after the value. The one place a thread… | `packages/harness-bridge/src/t3/events.ts:290-295` |

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `packages/harness-bridge/src/t3/events.ts:135` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-EventBody"></a>

**`EventBody`** · `packages/harness-bridge/src/t3/events.ts:195` · type · ×0 files · ×0 uses

```ts
export type EventBody<Event = EngineEvent>
```

A contract event before the cursor, session and time of its stream value are attached.

<a id="interface-ThreadState"></a>

**`ThreadState`** · `packages/harness-bridge/src/t3/events.ts:239-252` · type · ×0 files · ×0 uses

```ts
export type ThreadState
```

What the session scope's events are derived from: the thread record, its runs, run attempts and provider turns by
id, the contract item ids this iteration has announced, the fork's ids of the runtime requests known open and
of those announced by `dialog.requested`, the status lines seen, the texts of the queued runs' messages by message
id and the unread steer items by item id.

<a id="interface-events"></a>

**`events`** · `packages/harness-bridge/src/t3/events.ts:272-283` · function · ×0 files · ×0 uses

```ts
export function events(
  wire: Wire,
  scope: { session: SessionId } | { all: true },
  from?: Cursor,
): AsyncIterable<EngineEvent>
```

<a id="interface-threadValueEvents"></a>

**`threadValueEvents`** · `packages/harness-bridge/src/t3/events.ts:290-295` · function · ×0 files · ×0 uses

```ts
export function threadValueEvents(state: ThreadState, value: SequencedThreadValue, history: MappedHistory): EventBody[]
```

The contract events one thread stream value makes, in order; updates `state` to after the value.
The one place a thread stream value becomes events. `history`: the session's items and fold records before the
value's turn item, needed only by a fold or prune record (`historyBeforeContextEditRecord`).
