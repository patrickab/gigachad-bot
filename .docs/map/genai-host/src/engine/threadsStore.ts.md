# `genai-host/src/engine/threadsStore.ts`

The store of what the retired engine leaves behind for genai-host: moved threads (an old thread id kept as an alias of…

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
| [`FrozenHarness`](#interface-FrozenHarness) | type | ×1 | ×1 |  | `genai-host/src/engine/threadsStore.ts:40` |
| [`FrozenIndex`](#interface-FrozenIndex) | type | ×1 | ×1 |  | `genai-host/src/engine/threadsStore.ts:41` |
| [`ThreadsStore`](#interface-ThreadsStore) | type | ×1 | ×3 |  | `genai-host/src/engine/threadsStore.ts:44-58` |
| [`openThreadsStore`](#interface-openThreadsStore) | function | ×1 | ×1 |  | `genai-host/src/engine/threadsStore.ts:66-142` |
| [`FrozenThread`](#interface-FrozenThread) | type | ×0 | ×0 |  | `genai-host/src/engine/threadsStore.ts:42` |
| [`MovedThread`](#interface-MovedThread) | type | ×0 | ×0 |  | `genai-host/src/engine/threadsStore.ts:39` |
| [`THREADS_STORE_DIRECTORY`](#interface-THREADS_STORE_DIRECTORY) | constant | ×0 | ×0 | One store for every genai-host of the host. | `genai-host/src/engine/threadsStore.ts:37` |

<a id="interface-FrozenHarness"></a>

**`FrozenHarness`** · `genai-host/src/engine/threadsStore.ts:40` · type · ×1 files · ×1 uses

```ts
export type FrozenHarness
```

<a id="interface-FrozenIndex"></a>

**`FrozenIndex`** · `genai-host/src/engine/threadsStore.ts:41` · type · ×1 files · ×1 uses

```ts
export type FrozenIndex
```

<a id="interface-ThreadsStore"></a>

**`ThreadsStore`** · `genai-host/src/engine/threadsStore.ts:44-58` · type · ×1 files · ×3 uses

```ts
export type ThreadsStore
```

<a id="interface-openThreadsStore"></a>

**`openThreadsStore`** · `genai-host/src/engine/threadsStore.ts:66-142` · function · ×1 files · ×1 uses

```ts
export function openThreadsStore(directory: string = THREADS_STORE_DIRECTORY): ThreadsStore
```

<a id="interface-FrozenThread"></a>

**`FrozenThread`** · `genai-host/src/engine/threadsStore.ts:42` · type · ×0 files · ×0 uses

```ts
export type FrozenThread
```

<a id="interface-MovedThread"></a>

**`MovedThread`** · `genai-host/src/engine/threadsStore.ts:39` · type · ×0 files · ×0 uses

```ts
export type MovedThread
```

<a id="interface-THREADS_STORE_DIRECTORY"></a>

**`THREADS_STORE_DIRECTORY`** · `genai-host/src/engine/threadsStore.ts:37` · constant · ×0 files · ×0 uses

```ts
export const THREADS_STORE_DIRECTORY
```

One store for every genai-host of the host.
