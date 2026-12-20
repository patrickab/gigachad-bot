# `src/t3/events.ts`

Live resumable event stream of the t3 adapter: per-session thread stream or all-sessions shell stream.

Consumes:
- orchestration.subscribeThread values: snapshot (incl. runtimeRequests), event, text-delta, unknown-event, synchronized; with afterSequence and requestCompletionMarker to replay a deleted thread's events
- orchestration.subscribeShell values: thread.updated and thread.removed are read; thread.patched and others are ignored
- orchestration.getThreadProjection to tell a deleted thread (not_found) from an archived one on thread.removed
- dialogs.ts: the mapping of dialog turn items and runtime requests to DialogRequest and dialog outcomes, and which harnesses carry dialog events
- threadRuns.ts withRunResultFacts: a run's assistant-text and usage facts before turnResultOf maps it

Provides:
- events(wire, scope, from?) as AsyncIterable<EngineEvent>
- threadValueEvents(state, value)
- CAPABILITIES (none)

Invariants:
- Scope all yields session.updated (shell thread.updated) and session.deleted (a thread.removed of a gone thread whose replayed thread.deleted lies at or before the removal)
- An all-scope session.deleted carries the thread.deleted event's time and sequence as at and cursor, since the shell coalesces a thread's queued values differently live and on resume
- Scope session: the fork's thread.deleted yields session.deleted and ends the iteration; other thread record events yield session.updated from the whole thread record payload
- A deleted session's session scope cannot be resumed: its thread reads as gone (not_found)
- context.usage events derive from provider turn tokenUsage via contextUsage.ts
- Cursor resume the fork cannot replay rejects cursor_expired
- dialog.requested comes once per runtime request, with its first waiting approval_request / user_input_request item; dialog.ended once, with the first runtime-request.updated that ends a request known open
- The open and announced dialog request ids are carried in the session cursor, so both dialog events replay exactly
- Dialog events only for a harness dialogs.ts declares dialogs for

Facts:
- The fork's thread stream goes quiet after thread.deleted instead of ending
- The shell sends thread.removed for an archive and a deletion alike
- The fork sends an ended runtime request more than once (the orchestrator's record, then the harness's own)

## Directory

- [`src/t3/`](../t3.md)

## Imports

- [`src/t3/contextUsage.ts`](contextUsage.ts.md)
- [`src/t3/dialogs.ts`](dialogs.ts.md)
- [`src/t3/errors.ts`](errors.ts.md)
- [`src/t3/mapping.ts`](mapping.ts.md)
- [`src/t3/threadRuns.ts`](threadRuns.ts.md)
- [`src/t3/transcriptItems.ts`](transcriptItems.ts.md)
- [`src/t3/wire.ts`](wire.ts.md)
- [`src/t3/wireTypes.ts`](wireTypes.ts.md)

## Imported by

- [`src/t3/engine.ts`](engine.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CAPABILITIES`](#interface-CAPABILITIES) | constant | ×0 | ×0 |  | `src/t3/events.ts:83` |
| [`EventBody`](#interface-EventBody) | type | ×0 | ×0 | A contract event before the cursor, session and time of its stream value are attached. | `src/t3/events.ts:138` |
| [`ThreadState`](#interface-ThreadState) | type | ×0 | ×0 | What the session scope's events are derived from: the thread record, its runs, run attempts and provider turns by id,… | `src/t3/events.ts:176-184` |
| [`events`](#interface-events) | function | ×0 | ×0 |  | `src/t3/events.ts:198-209` |
| [`threadValueEvents`](#interface-threadValueEvents) | function | ×0 | ×0 | The contract events one thread stream value makes, in order; updates `state` to after the value. The one place a thread… | `src/t3/events.ts:215-254` |

<a id="interface-CAPABILITIES"></a>

**`CAPABILITIES`** · `src/t3/events.ts:83` · constant · ×0 files · ×0 uses

```ts
export const CAPABILITIES: ReadonlySet<Capability>
```

<a id="interface-EventBody"></a>

**`EventBody`** · `src/t3/events.ts:138` · type · ×0 files · ×0 uses

```ts
export type EventBody<Event = EngineEvent>
```

A contract event before the cursor, session and time of its stream value are attached.

<a id="interface-ThreadState"></a>

**`ThreadState`** · `src/t3/events.ts:176-184` · type · ×0 files · ×0 uses

```ts
export type ThreadState
```

What the session scope's events are derived from: the thread record, its runs, run attempts and provider turns by
id, the contract item ids this iteration has announced, and the fork's ids of the runtime requests known open and
of those announced by `dialog.requested`.

<a id="interface-events"></a>

**`events`** · `src/t3/events.ts:198-209` · function · ×0 files · ×0 uses

```ts
export function events(
  wire: Wire,
  scope: { session: SessionId } | { all: true },
  from?: Cursor,
): AsyncIterable<EngineEvent>
```

<a id="interface-threadValueEvents"></a>

**`threadValueEvents`** · `src/t3/events.ts:215-254` · function · ×0 files · ×0 uses

```ts
export function threadValueEvents(state: ThreadState, value: SequencedThreadValue): EventBody[]
```

The contract events one thread stream value makes, in order; updates `state` to after the value.
The one place a thread stream value becomes events.
