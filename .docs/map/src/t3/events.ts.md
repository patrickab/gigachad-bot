# `src/t3/events.ts`

Live, resumable events on the t3 fork: scope `{ session }` follows the thread's `orchestration.subscribeThread` stream,…

## Directory

- [`src/t3/`](../t3.md)

## Imports

- [`src/t3/contextUsage.ts`](contextUsage.ts.md)
- [`src/t3/errors.ts`](errors.ts.md)
- [`src/t3/mapping.ts`](mapping.ts.md)
- [`src/t3/transcriptItems.ts`](transcriptItems.ts.md)
- [`src/t3/wire.ts`](wire.ts.md)
- [`src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`src/t3/engine.ts`](engine.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `src/t3/events.ts:58` |
| [`EventBody`](#interface-EventBody) | type | ×0 | ×0 | A contract event before the cursor, session and time of its stream value are attached. | `src/t3/events.ts:111` |
| [`ThreadState`](#interface-ThreadState) | type | ×0 | ×0 | What the session scope's events are derived from: the thread record, its runs, run attempts and provider turns by id,… | `src/t3/events.ts:139-145` |
| [`events`](#interface-events) | function | ×0 | ×0 |  | `src/t3/events.ts:157-168` |
| [`threadValueEvents`](#interface-threadValueEvents) | function | ×0 | ×0 | The contract events one thread stream value makes, in order; updates `state` to after the value. The one place a thread… | `src/t3/events.ts:174-200` |

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `src/t3/events.ts:58` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-EventBody"></a>

**`EventBody`** · `src/t3/events.ts:111` · type · ×0 files · ×0 uses

```ts
export type EventBody<Event = EngineEvent>
```

A contract event before the cursor, session and time of its stream value are attached.

<a id="interface-ThreadState"></a>

**`ThreadState`** · `src/t3/events.ts:139-145` · type · ×0 files · ×0 uses

```ts
export type ThreadState
```

What the session scope's events are derived from: the thread record, its runs, run attempts and provider turns by
id, and the contract item ids this iteration has announced.

<a id="interface-events"></a>

**`events`** · `src/t3/events.ts:157-168` · function · ×0 files · ×0 uses

```ts
export function events(
  wire: Wire,
  scope: { session: SessionId } | { all: true },
  from?: Cursor,
): AsyncIterable<EngineEvent>
```

<a id="interface-threadValueEvents"></a>

**`threadValueEvents`** · `src/t3/events.ts:174-200` · function · ×0 files · ×0 uses

```ts
export function threadValueEvents(state: ThreadState, value: SequencedThreadValue): EventBody[]
```

The contract events one thread stream value makes, in order; updates `state` to after the value.
The one place a thread stream value becomes events.
