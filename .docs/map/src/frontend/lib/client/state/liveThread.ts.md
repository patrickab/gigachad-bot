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
| [`LiveThreadState`](#interface-LiveThreadState) | interface | ×12 | ×30 |  | `src/frontend/lib/client/state/liveThread.ts:44-55` |
| [`liveThread`](#interface-liveThread) | function | ×7 | ×8 | The thread's live state, shared by every view of it. | `src/frontend/lib/client/state/liveThread.ts:74-81` |
| [`LiveNotice`](#interface-LiveNotice) | interface | ×1 | ×1 | A notice shown live, as a toast: from the harness or a tool server. | `src/frontend/lib/client/state/liveThread.ts:37-42` |
| [`LiveThread`](#interface-LiveThread) | interface | ×1 | ×1 |  | `src/frontend/lib/client/state/liveThread.ts:57-63` |
| [`seedThreadSummary`](#interface-seedThreadSummary) | function | ×1 | ×2 | Show `summary` for its thread until the first read answers, when none is read yet. | `src/frontend/lib/client/state/liveThread.ts:89-92` |
| [`NOTICE_DURATION_MS`](#interface-NOTICE_DURATION_MS) | constant | ×0 | ×0 | How long a live notice shows: the old Pi tab's toast time. | `src/frontend/lib/client/state/liveThread.ts:69` |

<a id="interface-LiveThreadState"></a>

**`LiveThreadState`** · `src/frontend/lib/client/state/liveThread.ts:44-55` · interface · ×12 files · ×30 uses

```ts
export interface LiveThreadState
```

<a id="interface-liveThread"></a>

**`liveThread`** · `src/frontend/lib/client/state/liveThread.ts:74-81` · function · ×7 files · ×8 uses

```ts
export function liveThread(threadId: string): LiveThread
```

The thread's live state, shared by every view of it.

<a id="interface-LiveNotice"></a>

**`LiveNotice`** · `src/frontend/lib/client/state/liveThread.ts:37-42` · interface · ×1 files · ×1 uses

```ts
export interface LiveNotice
```

A notice shown live, as a toast: from the harness or a tool server.

<a id="interface-LiveThread"></a>

**`LiveThread`** · `src/frontend/lib/client/state/liveThread.ts:57-63` · interface · ×1 files · ×1 uses

```ts
export interface LiveThread
```

<a id="interface-seedThreadSummary"></a>

**`seedThreadSummary`** · `src/frontend/lib/client/state/liveThread.ts:89-92` · function · ×1 files · ×2 uses

```ts
export function seedThreadSummary(summary: ThreadSummary): void
```

Show `summary` for its thread until the first read answers, when none is read yet.

A thread just created or forked answers with its summary: seeding it lets the thread's first view show its model and thinking at
once instead of an empty top bar that fills only once the subscription read the thread.

<a id="interface-NOTICE_DURATION_MS"></a>

**`NOTICE_DURATION_MS`** · `src/frontend/lib/client/state/liveThread.ts:69` · constant · ×0 files · ×0 uses

```ts
export const NOTICE_DURATION_MS
```

How long a live notice shows: the old Pi tab's toast time.
