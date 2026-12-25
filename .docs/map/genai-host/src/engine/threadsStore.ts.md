# `genai-host/src/engine/threadsStore.ts`

Disk store for threads of the retired agent engine: which were moved to Pi, and read-only copies of the rest.

When the old engine was retired its threads had to stay visible. A moved thread is an old id that points to the Pi session continuing it; a frozen thread is a stored listing, transcript and images. genai-host's engine layer reads both from here.

Consumes:
- gigachad's state directory, where the store lies in `threads`

Provides:
- The moved threads by old id, and the frozen threads' index, transcripts and images
- Write operations for filling the store; at runtime only the rename of a moved thread uses one, to blank its title

Invariants:
- An old id once recorded never points to another Pi session: recording it again changes only its title
- Each file is replaced whole, and writes of one opened store run one after another
- A frozen thread is listed only once the index names it, so its transcript and images are written first
- Moved and frozen data fail apart: a broken file of one leaves the other readable

State:
- moved-threads.json and the frozen-threads folder with index, transcripts and images, one store for every genai-host of the host

Facts:
- A blank title of a moved thread means it was renamed: its Pi session's own title then counts
- A missing moved file means no moved threads, while a missing frozen index is an error
- File names are hashes of the ids, because an id may hold characters a path cannot
- A file with another version number than 1 is refused as unavailable
- Writes are ordered only within one opened store: two stores opened on the same folder, in one process or two, could lose an alias when both record one at once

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
| [`FrozenHarness`](#interface-FrozenHarness) | type | ×1 | ×1 |  | `genai-host/src/engine/threadsStore.ts:41` |
| [`FrozenIndex`](#interface-FrozenIndex) | type | ×1 | ×1 |  | `genai-host/src/engine/threadsStore.ts:42` |
| [`ThreadsStore`](#interface-ThreadsStore) | type | ×1 | ×3 |  | `genai-host/src/engine/threadsStore.ts:45-59` |
| [`openThreadsStore`](#interface-openThreadsStore) | function | ×1 | ×1 |  | `genai-host/src/engine/threadsStore.ts:67-143` |
| [`FrozenThread`](#interface-FrozenThread) | type | ×0 | ×0 |  | `genai-host/src/engine/threadsStore.ts:43` |
| [`MovedThread`](#interface-MovedThread) | type | ×0 | ×0 | `title`: blank once the thread was renamed, its Pi session's own title then counts. | `genai-host/src/engine/threadsStore.ts:40` |
| [`THREADS_STORE_DIRECTORY`](#interface-THREADS_STORE_DIRECTORY) | constant | ×0 | ×0 | One store for every genai-host of the host. | `genai-host/src/engine/threadsStore.ts:37` |

<a id="interface-FrozenHarness"></a>

**`FrozenHarness`** · `genai-host/src/engine/threadsStore.ts:41` · type · ×1 files · ×1 uses

```ts
export type FrozenHarness
```

<a id="interface-FrozenIndex"></a>

**`FrozenIndex`** · `genai-host/src/engine/threadsStore.ts:42` · type · ×1 files · ×1 uses

```ts
export type FrozenIndex
```

<a id="interface-ThreadsStore"></a>

**`ThreadsStore`** · `genai-host/src/engine/threadsStore.ts:45-59` · type · ×1 files · ×3 uses

```ts
export type ThreadsStore
```

<a id="interface-openThreadsStore"></a>

**`openThreadsStore`** · `genai-host/src/engine/threadsStore.ts:67-143` · function · ×1 files · ×1 uses

```ts
export function openThreadsStore(directory: string = THREADS_STORE_DIRECTORY): ThreadsStore
```

<a id="interface-FrozenThread"></a>

**`FrozenThread`** · `genai-host/src/engine/threadsStore.ts:43` · type · ×0 files · ×0 uses

```ts
export type FrozenThread
```

<a id="interface-MovedThread"></a>

**`MovedThread`** · `genai-host/src/engine/threadsStore.ts:40` · type · ×0 files · ×0 uses

```ts
export type MovedThread
```

`title`: blank once the thread was renamed, its Pi session's own title then counts.

<a id="interface-THREADS_STORE_DIRECTORY"></a>

**`THREADS_STORE_DIRECTORY`** · `genai-host/src/engine/threadsStore.ts:37` · constant · ×0 files · ×0 uses

```ts
export const THREADS_STORE_DIRECTORY
```

One store for every genai-host of the host.
