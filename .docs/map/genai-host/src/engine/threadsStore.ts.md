# `genai-host/src/engine/threadsStore.ts`

Disk store for threads of the retired agent engine: which were moved to Pi, and read-only copies of the rest.

A moved thread is an old id that points to the Pi session continuing it; a frozen thread is a stored listing, transcript and images. The engine layer reads both from here.

Consumes:
- gigachad's state folder, where the store lies in `threads`

Provides:
- The moved threads by old id, and the frozen threads' index, transcripts and images
- Blanking a moved thread's stored title, its one write

Invariants:
- Layout: `moved-threads.json` (`{version: 1, moved}`, old id to `{piSession, title}`), `frozen-threads/index.json` (`{version: 1, harnesses, threads}`), `frozen-threads/transcripts/<sha256 of thread id>.json` (`{version: 1, transcript}`), `frozen-threads/images/<sha256 of image id>` (raw bytes)
- An alias (old id to Pi session) is never removed and never pointed to another Pi session
- The frozen and the moved half fail independently: a missing moved file is an empty map, a missing folder `frozen-threads` means no frozen threads, a folder without its index is an error

State:
- moved-threads.json and the frozen-threads folder, one store for every genai-host of the host

Facts:
- A blank title of a moved thread means it was renamed
- A file with another version number than 1 is refused as unavailable

## Directory

- [`genai-host/src/engine/`](../engine.md)

## Imports

- [`genai-host/src/auth.ts`](../auth.ts.md)
- [`genai-host/src/json.ts`](../json.ts.md)

## Imported by

- [`genai-host/src/engine/index.ts`](index.ts.md)
- [`genai-host/src/engine/piThreads.ts`](piThreads.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FrozenHarness`](#interface-FrozenHarness) | type | ×1 | ×1 |  | `genai-host/src/engine/threadsStore.ts:24` |
| [`FrozenIndex`](#interface-FrozenIndex) | type | ×1 | ×1 |  | `genai-host/src/engine/threadsStore.ts:25` |
| [`ThreadsStore`](#interface-ThreadsStore) | type | ×1 | ×3 |  | `genai-host/src/engine/threadsStore.ts:27-36` |
| [`openThreadsStore`](#interface-openThreadsStore) | function | ×1 | ×1 |  | `genai-host/src/engine/threadsStore.ts:44-103` |
| [`MovedThread`](#interface-MovedThread) | type | ×0 | ×0 | A blank `title` leaves the Pi session's own title in place. | `genai-host/src/engine/threadsStore.ts:23` |
| [`THREADS_STORE_DIRECTORY`](#interface-THREADS_STORE_DIRECTORY) | constant | ×0 | ×0 | Shared by every genai-host of the host. | `genai-host/src/engine/threadsStore.ts:20` |

<a id="interface-FrozenHarness"></a>

**`FrozenHarness`** · `genai-host/src/engine/threadsStore.ts:24` · type · ×1 files · ×1 uses

```ts
export type FrozenHarness
```

<a id="interface-FrozenIndex"></a>

**`FrozenIndex`** · `genai-host/src/engine/threadsStore.ts:25` · type · ×1 files · ×1 uses

```ts
export type FrozenIndex
```

<a id="interface-ThreadsStore"></a>

**`ThreadsStore`** · `genai-host/src/engine/threadsStore.ts:27-36` · type · ×1 files · ×3 uses

```ts
export type ThreadsStore
```

<a id="interface-openThreadsStore"></a>

**`openThreadsStore`** · `genai-host/src/engine/threadsStore.ts:44-103` · function · ×1 files · ×1 uses

```ts
export function openThreadsStore(directory: string = THREADS_STORE_DIRECTORY): ThreadsStore
```

<a id="interface-MovedThread"></a>

**`MovedThread`** · `genai-host/src/engine/threadsStore.ts:23` · type · ×0 files · ×0 uses

```ts
export type MovedThread
```

A blank `title` leaves the Pi session's own title in place.

<a id="interface-THREADS_STORE_DIRECTORY"></a>

**`THREADS_STORE_DIRECTORY`** · `genai-host/src/engine/threadsStore.ts:20` · constant · ×0 files · ×0 uses

```ts
export const THREADS_STORE_DIRECTORY
```

Shared by every genai-host of the host.
