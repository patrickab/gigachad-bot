# `src/frontend/lib/client/state/threadLists.ts`

Shares the user's agent thread lists and the catalogue of agent engines, and starts or forks threads.

Consumes:
- The thread list, harness, create and fork routes
- The thread socket's change signal

Provides:
- One shared list per filter, live while watched
- The harnesses with their models and capabilities, which gate optional controls
- New and forked threads that appear in the lists at once

Invariants:
- Threads are created and forked through here: this refreshes the lists and seeds the new thread's live summary, which a bare route call does not

Facts:
- Lists follow changes only while `watchThreadLists` holds the socket open
- A socket reopened after a drop reads every list again, since signals sent meanwhile are lost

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
