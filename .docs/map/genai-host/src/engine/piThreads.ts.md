# `genai-host/src/engine/piThreads.ts`

Shows threads of a retired agent engine next to the current ones, so every old thread keeps its id.

The app once ran threads on another engine. Some were moved to Pi, the current engine, under a new session id; others are frozen and can only be read. This layer wraps the Pi engine so the rest of the system sees one engine and its own thread ids.

Consumes:
- A connected Pi engine
- The store of moved and frozen threads, which it only reads, except that a rename of a moved thread blanks its stored title

Provides:
- One engine in which moved threads answer under their old id and frozen threads can be listed, searched by title and read
- A plain-words refusal for any attempt to continue or change a frozen thread

Invariants:
- Pi session ids are translated back to thread ids in summaries, search matches, events, transcripts and dialogs
- A moved thread is never listed a second time under its Pi session id; only `harnessSessionId` keeps the Pi id
- Lists are merged and paged here, newest first with ties by id, each thread once
- A thread directory that holds a failure is not kept, so the next call reads the store again
- A rename blanks the stored title in memory before Pi renames and puts it back when Pi or the store fails
- Reading the store again never replaces a title already held

State:
- The thread directory read from the store on first use, kept for the engine's life once read whole
- The last logged reason why the frozen threads could not be read
- The titles of moved threads, shared by every directory it loads

Facts:
- A missing frozen index counts as unreadable, and only tests write one: on a machine without it, every call rereads the store, and a call on a thread that was not moved costs an extra session lookup
- With the moved threads unreadable every call fails, because ids cannot be told apart
- Each list call reads Pi's whole matching listing before it cuts a page, also when no frozen thread exists
- A frozen thread answers checkpoints, dialogs and pending messages with an empty list; usage is refused as unsupported
- Once the directory was read whole, a change made to the store elsewhere shows only after a restart
- An event stream subscribes only once iterated; a frozen thread's stream stays silent and open
- Results of `btw`, `handoff` and `awaitTurn` pass through untranslated
- Run hooks get Pi's session ids, not thread ids

## Directory

- [`genai-host/src/engine/`](../engine.md)

## Imports

- [`genai-host/src/engine/threadsStore.ts`](threadsStore.ts.md)

## Imported by

- [`genai-host/src/engine/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiThreadsEngine`](#interface-PiThreadsEngine) | class | ×1 | ×2 |  | `genai-host/src/engine/piThreads.ts:93-405` |
| [`PiThreadsOptions`](#interface-PiThreadsOptions) | type | ×0 | ×0 |  | `genai-host/src/engine/piThreads.ts:74` |

<a id="interface-PiThreadsEngine"></a>

**`PiThreadsEngine`** · `genai-host/src/engine/piThreads.ts:93-405` · class · ×1 files · ×2 uses

```ts
export class PiThreadsEngine implements Engine
```

<a id="interface-PiThreadsOptions"></a>

**`PiThreadsOptions`** · `genai-host/src/engine/piThreads.ts:74` · type · ×0 files · ×0 uses

```ts
export type PiThreadsOptions
```
