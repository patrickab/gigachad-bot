# `genai-host/src/engine/ownThreads.ts`

Keeps a workspace's live preview from changing the user's real threads: it may change only threads it created.

A live preview of a factory workspace runs against the same agent engine as the real app, so it sees the owner's threads. This guard stands before the engine calls of the preview's call route and tool server: reading stays possible, a change to a foreign thread is refused in plain words.

Consumes:
- The file GIGACHAD_OWN_THREADS_FILE names, a JSON list of thread ids

Provides:
- A guard around each engine call that refuses foreign changes and records created, forked and deleted threads

Invariants:
- A method is refused on a foreign thread unless it is listed as reading or as naming no thread, so a new engine method is refused by default
- A created or forked thread is recorded before its call answers
- This process is the only writer of the file, and reads it again for every decision

State:
- The list of own thread ids in that file, which the backend reads too

Facts:
- A missing file means no own threads; a malformed one blocks every change, thread creation included
- Listing the commands of a foreign thread answers an empty list instead of an error
- An answer to a dialog names no thread, so the guard searches the open dialogs of all own threads for it

## Directory

- [`genai-host/src/engine/`](../engine.md)

## Imports

- [`genai-host/src/json.ts`](../json.ts.md)

## Imported by

- [`genai-host/src/engine/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createOwnThreadsGuard`](#interface-createOwnThreadsGuard) | function | ×1 | ×1 |  | `genai-host/src/engine/ownThreads.ts:43-90` |
| [`GuardedCall`](#interface-GuardedCall) | type | ×0 | ×0 |  | `genai-host/src/engine/ownThreads.ts:32-38` |
| [`OwnThreadsGuard`](#interface-OwnThreadsGuard) | type | ×0 | ×0 | Runs a call that may go through and records the threads it creates or deletes; refuses a change to a foreign thread. | `genai-host/src/engine/ownThreads.ts:41` |

<a id="interface-createOwnThreadsGuard"></a>

**`createOwnThreadsGuard`** · `genai-host/src/engine/ownThreads.ts:43-90` · function · ×1 files · ×1 uses

```ts
export function createOwnThreadsGuard(path: string): OwnThreadsGuard
```

<a id="interface-GuardedCall"></a>

**`GuardedCall`** · `genai-host/src/engine/ownThreads.ts:32-38` · type · ×0 files · ×0 uses

```ts
export type GuardedCall
```

<a id="interface-OwnThreadsGuard"></a>

**`OwnThreadsGuard`** · `genai-host/src/engine/ownThreads.ts:41` · type · ×0 files · ×0 uses

```ts
export type OwnThreadsGuard
```

Runs a call that may go through and records the threads it creates or deletes; refuses a change to a foreign thread.
