# `src/frontend/features/threads/threadLists.ts`

The user's thread lists and the harness catalog, shared by every view through `lib/resource`.

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/features/threads/threadSocket.ts`](threadSocket.ts.md)
- [`src/frontend/features/threads/types.ts`](types.ts.md)
- [`src/frontend/features/threads/useResource.ts`](useResource.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/resource.ts`](../../lib/resource.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTab.tsx`](../pi/PiTab.tsx.md)
- [`src/frontend/features/pi/ThreadView.tsx`](../pi/ThreadView.tsx.md)
- [`src/frontend/features/pi/useThreadTurnActions.ts`](../pi/useThreadTurnActions.ts.md)
- [`src/frontend/features/threads/useThread.ts`](useThread.ts.md)
- [`src/frontend/features/threads/useThreadReviewTarget.ts`](useThreadReviewTarget.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createThread`](#interface-createThread) | function | ×2 | ×2 | Start a thread, registered to the current user. | `src/frontend/features/threads/threadLists.ts:47-51` |
| [`forkThread`](#interface-forkThread) | function | ×1 | ×1 | A new thread holding `threadId`'s transcript up to the checkpoint, registered to the current user. | `src/frontend/features/threads/threadLists.ts:54-58` |
| [`useHarnessCatalog`](#interface-useHarnessCatalog) | function | ×1 | ×1 | The harness catalog with its read's state: `isSettled` once it answered a value or failed (`error`). | `src/frontend/features/threads/threadLists.ts:41-44` |
| [`useHarnesses`](#interface-useHarnesses) | function | ×1 | ×1 | Every harness and its models, empty until read: feeds the model picker, `capabilities` gate optional controls. | `src/frontend/features/threads/threadLists.ts:36-38` |
| [`useThreads`](#interface-useThreads) | function | ×1 | ×1 | The user's threads matching `filter`, kept live. | `src/frontend/features/threads/threadLists.ts:29-33` |

<a id="interface-createThread"></a>

**`createThread`** · `src/frontend/features/threads/threadLists.ts:47-51` · function · ×2 files · ×2 uses

```ts
export async function createThread(thread: NewThread): Promise<ThreadSummary>
```

Start a thread, registered to the current user.

<a id="interface-forkThread"></a>

**`forkThread`** · `src/frontend/features/threads/threadLists.ts:54-58` · function · ×1 files · ×1 uses

```ts
export async function forkThread(threadId: string, checkpointId: CheckpointId): Promise<ThreadSummary>
```

A new thread holding `threadId`'s transcript up to the checkpoint, registered to the current user.

<a id="interface-useHarnessCatalog"></a>

**`useHarnessCatalog`** · `src/frontend/features/threads/threadLists.ts:41-44` · function · ×1 files · ×1 uses

```ts
export function useHarnessCatalog(): { harnesses: Harness[]; error: string | null; isSettled: boolean }
```

The harness catalog with its read's state: `isSettled` once it answered a value or failed (`error`).

<a id="interface-useHarnesses"></a>

**`useHarnesses`** · `src/frontend/features/threads/threadLists.ts:36-38` · function · ×1 files · ×1 uses

```ts
export function useHarnesses(): Harness[]
```

Every harness and its models, empty until read: feeds the model picker, `capabilities` gate optional controls.

<a id="interface-useThreads"></a>

**`useThreads`** · `src/frontend/features/threads/threadLists.ts:29-33` · function · ×1 files · ×1 uses

```ts
export function useThreads(filter: ThreadListFilter = {}): { threads: ThreadSummary[]; loading: boolean; error: string | null }
```

The user's threads matching `filter`, kept live.
