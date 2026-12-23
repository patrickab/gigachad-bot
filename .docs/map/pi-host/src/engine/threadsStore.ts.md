# `pi-host/src/engine/threadsStore.ts`

The store of what the retired engine leaves behind for pi-host: moved threads (an old thread id kept as an alias of the…

## Directory

- [`pi-host/src/engine/`](../engine.md)

## Imports

- [`pi-host/src/auth.ts`](../auth.ts.md)

## Imported by

- [`pi-host/src/engine/index.ts`](index.ts.md)
- [`pi-host/src/engine/piThreads.ts`](piThreads.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FrozenHarness`](#interface-FrozenHarness) | type | ×1 | ×1 |  | `pi-host/src/engine/threadsStore.ts:38` |
| [`FrozenIndex`](#interface-FrozenIndex) | type | ×1 | ×1 |  | `pi-host/src/engine/threadsStore.ts:39` |
| [`ThreadsStore`](#interface-ThreadsStore) | type | ×1 | ×3 |  | `pi-host/src/engine/threadsStore.ts:42-56` |
| [`openThreadsStore`](#interface-openThreadsStore) | function | ×1 | ×1 |  | `pi-host/src/engine/threadsStore.ts:64-138` |
| [`FrozenThread`](#interface-FrozenThread) | type | ×0 | ×0 |  | `pi-host/src/engine/threadsStore.ts:40` |
| [`MovedThread`](#interface-MovedThread) | type | ×0 | ×0 |  | `pi-host/src/engine/threadsStore.ts:37` |
| [`THREADS_STORE_DIRECTORY`](#interface-THREADS_STORE_DIRECTORY) | constant | ×0 | ×0 | One store for every pi-host of the host. | `pi-host/src/engine/threadsStore.ts:35` |

<a id="interface-FrozenHarness"></a>

**`FrozenHarness`** · `pi-host/src/engine/threadsStore.ts:38` · type · ×1 files · ×1 uses

```ts
export type FrozenHarness
```

<a id="interface-FrozenIndex"></a>

**`FrozenIndex`** · `pi-host/src/engine/threadsStore.ts:39` · type · ×1 files · ×1 uses

```ts
export type FrozenIndex
```

<a id="interface-ThreadsStore"></a>

**`ThreadsStore`** · `pi-host/src/engine/threadsStore.ts:42-56` · type · ×1 files · ×3 uses

```ts
export type ThreadsStore
```

<a id="interface-openThreadsStore"></a>

**`openThreadsStore`** · `pi-host/src/engine/threadsStore.ts:64-138` · function · ×1 files · ×1 uses

```ts
export function openThreadsStore(directory: string = THREADS_STORE_DIRECTORY): ThreadsStore
```

<a id="interface-FrozenThread"></a>

**`FrozenThread`** · `pi-host/src/engine/threadsStore.ts:40` · type · ×0 files · ×0 uses

```ts
export type FrozenThread
```

<a id="interface-MovedThread"></a>

**`MovedThread`** · `pi-host/src/engine/threadsStore.ts:37` · type · ×0 files · ×0 uses

```ts
export type MovedThread
```

<a id="interface-THREADS_STORE_DIRECTORY"></a>

**`THREADS_STORE_DIRECTORY`** · `pi-host/src/engine/threadsStore.ts:35` · constant · ×0 files · ×0 uses

```ts
export const THREADS_STORE_DIRECTORY
```

One store for every pi-host of the host.
