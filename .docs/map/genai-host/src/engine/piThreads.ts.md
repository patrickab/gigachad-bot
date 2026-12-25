# `genai-host/src/engine/piThreads.ts`

Shows threads of a retired agent engine next to the current ones, so every old thread keeps its id.

The app once ran threads on another engine. Some were moved to Pi, the current engine, under a new session id; others are frozen and can only be read. This layer wraps the Pi engine and hides the difference: the rest of the system sees one engine and its own thread ids.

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
- A thread directory that holds a failure is not kept: the bridge keeps this engine after a failed call, so nothing else would read the store again
- A rename blanks the stored title in memory before Pi renames, since the event Pi sends is mapped with that title; when Pi or the store fails the title is put back, so a retry blanks it again
- Reading the store again never replaces a title already held: a rename under way is not in the store yet

State:
- The thread directory read from the store on first use, kept for the life of this engine once it was read whole
- The last logged reason why the frozen threads could not be read, so the repeated reads log it once
- The titles of moved threads, one set per engine shared by every directory it loads, so a rename also reaches event streams opened with an earlier directory

Facts:
- A moved thread shows its stored title until it is renamed, from then on the title of its Pi session
- Each list call reads Pi's whole matching listing before it cuts a page, so a list with a limit reads the whole listing once per page
- A list without a limit answers every thread in one page
- A frozen thread answers checkpoints, dialogs and pending messages with an empty list, but token and context usage are refused as unsupported
- Once the directory was read whole, a change made to the store elsewhere shows only after a restart of genai-host
- With the moved threads unreadable every call fails, because ids cannot be told apart; the next call tries again
- With the frozen threads unreadable Pi's threads still work, but each call reads the store again and one on a thread that was not moved costs an extra lookup
- An event stream subscribes only once it is iterated, since the thread's route is looked up first
- A frozen thread's event stream stays silent and open: an ended stream would mean the thread was deleted
- A frozen transcript is read whole from the store for every page asked
- Results of `btw`, `handoff` and `awaitTurn` pass through untranslated
- Run hooks get Pi's session ids, not thread ids; genai-host registers none
- Model requests and resource usage pass to Pi under the Pi session id, so a frozen thread refuses both

## Directory

- [`genai-host/src/engine/`](../engine.md)

## Imports

- [`genai-host/src/engine/threadsStore.ts`](threadsStore.ts.md)

## Imported by

- [`genai-host/src/engine/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiThreadsEngine`](#interface-PiThreadsEngine) | class | ×1 | ×2 |  | `genai-host/src/engine/piThreads.ts:94-407` |
| [`PiThreadsOptions`](#interface-PiThreadsOptions) | type | ×0 | ×0 |  | `genai-host/src/engine/piThreads.ts:75` |

<a id="interface-PiThreadsEngine"></a>

**`PiThreadsEngine`** · `genai-host/src/engine/piThreads.ts:94-407` · class · ×1 files · ×2 uses

```ts
export class PiThreadsEngine implements Engine
```

<a id="interface-PiThreadsOptions"></a>

**`PiThreadsOptions`** · `genai-host/src/engine/piThreads.ts:75` · type · ×0 files · ×0 uses

```ts
export type PiThreadsOptions
```
