# `pi-host/src/engine/piThreads.ts`

The Engine pi-host serves: the Pi engine plus the threads store's moved threads (old ids) and frozen read-only threads.

Wraps harness-bridge's Pi engine so every thread the app ever showed keeps its id: moved threads are routed to their Pi session under the old id with the stored title, frozen threads are listed, searched and read from the threads store and refuse every change. The bridge in index.ts builds one per connection, so the store is read again after a reconnect.

Consumes:
- A connected Pi Engine (connectPi)
- threadsStore.ts: movedThreads, frozenIndex, frozenTranscript, frozenImage (read only; frozenImage undefined becomes Pi's not_found)

Provides:
- PiThreadsEngine({pi, store}): an Engine with gigachad thread ids
- isFrozen(id): whether a thread is frozen; the bridge skips the turn-start refresh for those
- A moved thread's summary keeps Pi's harnessSessionId, which is the Pi session id: callers learn the serving Pi session from getSession(threadId).harnessSessionId

Invariants:
- Never writes the store; nothing writes it at runtime
- A thread is frozen by being in the frozen index, never by its harness: frozen pi-bare threads exist and are read-only too
- A Pi session that serves a moved thread is never listed under its own id; ids are rewritten in summaries, events, dialog requests and subagent items
- Frozen threads: checkpoints, pendingMessages, pendingDialogs and session events answer empty; every other per-thread call rejects unsupported with a readable text; status never running, whatever was stored
- Frozen harnesses not served by Pi are answered after Pi's with no capabilities and no models; Pi's own harnesses stay untouched
- Moved file unreadable: every call rejects unavailable (also usage, awaitTurn, image and answerDialog, which load the directory first), the next call reads again
- Frozen index unreadable or missing: list, search and harnesses answer Pi's part; an id that is no alias and that Pi's getSession does not know rejects the store's unavailable; every call on a Pi-native thread then costs one extra getSession
- list merges Pi's whole listing with the frozen threads and pages itself (newest first, ties by id); search dedupes, Pi's matches first, frozen ones by case-insensitive title substring
- image: Pi first, a frozen image only when Pi answers not_found

State:
- The thread directory (aliases, titles, frozen summaries) in memory per instance, loaded on first use

## Directory

- [`pi-host/src/engine/`](../engine.md)

## Imports

- [`pi-host/src/engine/threadsStore.ts`](threadsStore.ts.md)

## Imported by

- [`pi-host/src/engine/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiThreadsEngine`](#interface-PiThreadsEngine) | class | ×1 | ×2 |  | `pi-host/src/engine/piThreads.ts:87-333` |
| [`PiThreadsOptions`](#interface-PiThreadsOptions) | type | ×0 | ×0 |  | `pi-host/src/engine/piThreads.ts:67` |

<a id="interface-PiThreadsEngine"></a>

**`PiThreadsEngine`** · `pi-host/src/engine/piThreads.ts:87-333` · class · ×1 files · ×2 uses

```ts
export class PiThreadsEngine implements Engine
```

<a id="interface-PiThreadsOptions"></a>

**`PiThreadsOptions`** · `pi-host/src/engine/piThreads.ts:67` · type · ×0 files · ×0 uses

```ts
export type PiThreadsOptions
```
