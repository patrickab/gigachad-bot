# `src/frontend/lib/client/state/threadLists.ts`

Shares the user's agent thread lists and the catalogue of agent engines and models, and starts or forks threads.

Every view that lists threads by folder or archived state reads the same shared copy per filter, which stays current while someone watches it. React components reach it through the hooks in `features/threads/threadLists.ts`.

Consumes:
- The thread list, harness, create and fork routes
- The thread socket's change signal and its reopen after a drop

Provides:
- One shared list per filter, read again whenever threads changed
- The harnesses with their models and capabilities, which gate optional controls
- New and forked threads whose first view shows their model at once

Invariants:
- Threads are created and forked through here: this reads the lists again and seeds the new thread's live summary, which a bare route call does not

Facts:
- A list follows changes only while a watcher holds the socket
- Any changed thread makes every list be read again, whatever its filter

## Directory

- [`src/frontend/lib/client/state/`](../state.md)

## Imports

- [`src/frontend/lib/client/api/index.ts`](../api/index.ts.md)
- [`src/frontend/lib/client/state/liveThread.ts`](liveThread.ts.md)
- [`src/frontend/lib/client/state/resource.ts`](resource.ts.md)
- [`src/frontend/lib/client/state/threadTypes.ts`](threadTypes.ts.md)
- [`src/frontend/lib/client/streams/threadSocket.ts`](../streams/threadSocket.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createThread`](#interface-createThread) | function | ×1 | ×1 | Start a thread, registered to the current user. | `src/frontend/lib/client/state/threadLists.ts:38-43` |
| [`forkListedThread`](#interface-forkListedThread) | function | ×1 | ×1 | A new thread holding `threadId`'s transcript up to the checkpoint, registered to the current user. | `src/frontend/lib/client/state/threadLists.ts:46-51` |
| [`harnessesResource`](#interface-harnessesResource) | constant | ×1 | ×2 | Every harness and its models: feeds the model picker, `capabilities` gate optional controls. | `src/frontend/lib/client/state/threadLists.ts:17` |
| [`threadListResource`](#interface-threadListResource) | function | ×1 | ×1 | The user's threads matching `filter`. | `src/frontend/lib/client/state/threadLists.ts:24-26` |
| [`watchThreadLists`](#interface-watchThreadLists) | function | ×1 | ×1 | Keep every thread list live; returns the stop. | `src/frontend/lib/client/state/threadLists.ts:33-35` |

<a id="interface-createThread"></a>

**`createThread`** · `src/frontend/lib/client/state/threadLists.ts:38-43` · function · ×1 files · ×1 uses

```ts
export async function createThread(thread: NewThread): Promise<ThreadSummary>
```

Start a thread, registered to the current user.

<a id="interface-forkListedThread"></a>

**`forkListedThread`** · `src/frontend/lib/client/state/threadLists.ts:46-51` · function · ×1 files · ×1 uses

```ts
export async function forkListedThread(threadId: string, checkpointId: CheckpointId): Promise<ThreadSummary>
```

A new thread holding `threadId`'s transcript up to the checkpoint, registered to the current user.

<a id="interface-harnessesResource"></a>

**`harnessesResource`** · `src/frontend/lib/client/state/threadLists.ts:17` · constant · ×1 files · ×2 uses

```ts
export const harnessesResource
```

Every harness and its models: feeds the model picker, `capabilities` gate optional controls.

<a id="interface-threadListResource"></a>

**`threadListResource`** · `src/frontend/lib/client/state/threadLists.ts:24-26` · function · ×1 files · ×1 uses

```ts
export function threadListResource(filter: ThreadListFilter = {}): Resource<ThreadSummary[]>
```

The user's threads matching `filter`.

<a id="interface-watchThreadLists"></a>

**`watchThreadLists`** · `src/frontend/lib/client/state/threadLists.ts:33-35` · function · ×1 files · ×1 uses

```ts
export function watchThreadLists(): () => void
```

Keep every thread list live; returns the stop.
