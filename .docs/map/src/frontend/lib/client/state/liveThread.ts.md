# `src/frontend/lib/client/state/liveThread.ts`

One agent thread's live state on the shared socket (`threadSocket.ts`): summary, transcript, context usage, connection.

## Directory

- [`src/frontend/lib/client/state/`](../state.md)

## Imports

- [`src/frontend/lib/client/api/index.ts`](../api/index.ts.md)
- [`src/frontend/lib/client/setup.ts`](../setup.ts.md)
- [`src/frontend/lib/client/state/threadTypes.ts`](threadTypes.ts.md)
- [`src/frontend/lib/client/state/transcript.ts`](transcript.ts.md)
- [`src/frontend/lib/client/streams/connection.ts`](../streams/connection.ts.md)
- [`src/frontend/lib/client/streams/threadSocket.ts`](../streams/threadSocket.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md)
- [`src/frontend/lib/store.ts`](../../store.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)
- [`src/frontend/lib/client/state/threadLists.ts`](threadLists.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LiveThreadState`](#interface-LiveThreadState) | interface | ×11 | ×25 |  | `src/frontend/lib/client/state/liveThread.ts:26-35` |
| [`liveThread`](#interface-liveThread) | function | ×8 | ×9 | The thread's live state, shared by every view of it. | `src/frontend/lib/client/state/liveThread.ts:51-58` |
| [`LiveThread`](#interface-LiveThread) | interface | ×1 | ×1 |  | `src/frontend/lib/client/state/liveThread.ts:37-43` |
| [`seedThreadSummary`](#interface-seedThreadSummary) | function | ×1 | ×2 | Show `summary` for its thread until the first read answers, when none is read yet. | `src/frontend/lib/client/state/liveThread.ts:66-69` |

<a id="interface-LiveThreadState"></a>

**`LiveThreadState`** · `src/frontend/lib/client/state/liveThread.ts:26-35` · interface · ×11 files · ×25 uses

```ts
export interface LiveThreadState
```

<a id="interface-liveThread"></a>

**`liveThread`** · `src/frontend/lib/client/state/liveThread.ts:51-58` · function · ×8 files · ×9 uses

```ts
export function liveThread(threadId: string): LiveThread
```

The thread's live state, shared by every view of it.

<a id="interface-LiveThread"></a>

**`LiveThread`** · `src/frontend/lib/client/state/liveThread.ts:37-43` · interface · ×1 files · ×1 uses

```ts
export interface LiveThread
```

<a id="interface-seedThreadSummary"></a>

**`seedThreadSummary`** · `src/frontend/lib/client/state/liveThread.ts:66-69` · function · ×1 files · ×2 uses

```ts
export function seedThreadSummary(summary: ThreadSummary): void
```

Show `summary` for its thread until the first read answers, when none is read yet.

A thread just created or forked answers with its summary: seeding it lets the thread's first view show its model and thinking at
once instead of an empty top bar that fills only once the subscription read the thread.
