# `genai-host/src/engine/piThreads.ts`

Shows threads of a retired agent engine next to the current ones, so every old thread keeps its id.

The app once ran threads on another engine. Some were moved to Pi, the current engine, under a new session id; others are frozen and can only be read. This layer wraps the Pi engine so the rest of the system sees one engine and its own thread ids.

Consumes:
- A connected Pi engine, whose `list` answers every session when given no `limit`
- The store of moved and frozen threads, which it only reads, except that a rename of a moved thread blanks its stored title

Provides:
- One engine in which moved threads answer under their old id and frozen threads can be listed, searched by title and read
- A plain-words refusal for any attempt to continue, change or delete a frozen thread

Invariants:
- Pi session ids are translated back to thread ids in summaries, search matches, events and dialogs
- A moved thread is never listed a second time under its Pi session id; its summary keeps Pi's `harnessSessionId`, which is how a caller learns the Pi session id
- A frozen thread answers reads, its live state reading as empty; every other call rejects `unsupported`, `sessionUsage` included, so it never reports zeros
- A thread directory that holds a failure is not kept, so the next call reads the store again
- A rename blanks the stored title in memory before Pi renames and puts it back when Pi or the store fails
- Reading the store again never replaces a title already held

State:
- The thread directory read from the store on first use, kept for the engine's life once read whole
- The last logged reason why the frozen threads could not be read
- The titles of moved threads, shared by every directory it loads

Facts:
- The directory is cached once read whole, so a later change to the store shows only after a restart of genai-host
- With the moved threads unreadable every call rejects, because ids cannot be told apart
- With the frozen threads unreadable, each call on a Pi-native thread costs an extra `getSession` and rereads the store
- `list` and a frozen thread's transcript come whole and reject a `cursor`, `skip` or `limit` with `invalid_input`; a Pi thread's transcript passes them to Pi
- `image` asks Pi alone, so no image of a frozen thread is served from the store
- A frozen thread answers checkpoints, dialogs and pending messages with an empty list and `sentTurn` with null
- An event stream subscribes only once iterated; a frozen thread's stream stays silent and open
- Results of `btw`, `handoff` and `awaitTurn` pass through untranslated
- Run hooks reach Pi unchanged, so their callbacks see Pi's session ids

## Directory

- [`genai-host/src/engine/`](../engine.md)

## Imports

- [`genai-host/src/engine/threadsStore.ts`](threadsStore.ts.md)

## Imported by

- [`genai-host/src/engine/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiThreadsEngine`](#interface-PiThreadsEngine) | class | ×1 | ×2 |  | `genai-host/src/engine/piThreads.ts:63-367` |
| [`PiThreadsOptions`](#interface-PiThreadsOptions) | type | ×0 | ×0 |  | `genai-host/src/engine/piThreads.ts:45` |

<a id="interface-PiThreadsEngine"></a>

**`PiThreadsEngine`** · `genai-host/src/engine/piThreads.ts:63-367` · class · ×1 files · ×2 uses

```ts
export class PiThreadsEngine implements Engine
```

<a id="interface-PiThreadsOptions"></a>

**`PiThreadsOptions`** · `genai-host/src/engine/piThreads.ts:45` · type · ×0 files · ×0 uses

```ts
export type PiThreadsOptions
```
