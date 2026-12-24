# `src/frontend/lib/client/state/liveThread.ts`

Keeps one agent thread's transcript, status, notices and connection current for every view showing it.

Opening a thread view attaches to its shared state. That subscribes the thread on the page's socket, reads the transcript over HTTP and applies the events that arrive from then on. When the last view lets go, it unsubscribes and empties the state.

Consumes:
- The thread socket's events, reload requests and change signals
- The thread HTTP reads: summary, items, checkpoints, pending messages, context usage, history, UI parts and tool status
- The pure mapping of `transcript.ts`

Provides:
- One observable state per thread, shared by all its views
- A re-read on request, which a caller needs after a rewind because the engine announces no removed items
- Current usage sums in `threadUsage.ts`: each ended turn is handed over once, and the sums are read again after every load but the first

Invariants:
- Events that arrive during a reload are held and applied after it, so none is lost or doubled
- Each kind of read has a generation counter, and an outdated answer is dropped
- An ended turn's usage is counted when its event arrives, not when its batch is applied, so it is never added to sums read in between

State:
- A module-level registry of threads; entries stay registered after release, with their state reset

Facts:
- Events are applied in one batch per display frame, so a burst of deltas renders once
- 409 from checkpoints or pending messages means the harness lacks them and reads as none; a failed context-usage read is ignored
- Notices show for 6 s and come only from live events, so a reload never repeats them
- An imported thread's earlier history is read again on every summary change, which only follows the display: continuing the thread uses the engine's copy from the import
- A new or forked thread is seeded with its summary, so its first view is not empty while the subscription reads
- UI parts and tool status are kept across reloads and placed again, so they do not wait for their re-read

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
| [`LiveThreadState`](#interface-LiveThreadState) | interface | ×14 | ×34 |  | `src/frontend/lib/client/state/liveThread.ts:48-59` |
| [`liveThread`](#interface-liveThread) | function | ×8 | ×9 | The thread's live state, shared by every view of it. | `src/frontend/lib/client/state/liveThread.ts:80-87` |
| [`LiveNotice`](#interface-LiveNotice) | interface | ×1 | ×1 | A notice shown live, as a toast: from the harness or a tool server. | `src/frontend/lib/client/state/liveThread.ts:41-46` |
| [`LiveThread`](#interface-LiveThread) | interface | ×1 | ×1 |  | `src/frontend/lib/client/state/liveThread.ts:61-67` |
| [`seedThreadSummary`](#interface-seedThreadSummary) | function | ×1 | ×2 | Show `summary` for its thread until the first read answers, when none is read yet. | `src/frontend/lib/client/state/liveThread.ts:95-98` |
| [`NOTICE_DURATION_MS`](#interface-NOTICE_DURATION_MS) | constant | ×0 | ×0 | How long a live notice shows: the old Pi tab's toast time. | `src/frontend/lib/client/state/liveThread.ts:73` |
| [`errorLine`](#interface-errorLine) | function | ×0 | ×0 | A failure as one short line: the thread shows `error` in a single notice row, never a page of text. | `src/frontend/lib/client/state/liveThread.ts:143-146` |

<a id="interface-LiveThreadState"></a>

**`LiveThreadState`** · `src/frontend/lib/client/state/liveThread.ts:48-59` · interface · ×14 files · ×34 uses

```ts
export interface LiveThreadState
```

<a id="interface-liveThread"></a>

**`liveThread`** · `src/frontend/lib/client/state/liveThread.ts:80-87` · function · ×8 files · ×9 uses

```ts
export function liveThread(threadId: string): LiveThread
```

The thread's live state, shared by every view of it.

<a id="interface-LiveNotice"></a>

**`LiveNotice`** · `src/frontend/lib/client/state/liveThread.ts:41-46` · interface · ×1 files · ×1 uses

```ts
export interface LiveNotice
```

A notice shown live, as a toast: from the harness or a tool server.

<a id="interface-LiveThread"></a>

**`LiveThread`** · `src/frontend/lib/client/state/liveThread.ts:61-67` · interface · ×1 files · ×1 uses

```ts
export interface LiveThread
```

<a id="interface-seedThreadSummary"></a>

**`seedThreadSummary`** · `src/frontend/lib/client/state/liveThread.ts:95-98` · function · ×1 files · ×2 uses

```ts
export function seedThreadSummary(summary: ThreadSummary): void
```

Show `summary` for its thread until the first read answers, when none is read yet.

A thread just created or forked answers with its summary: seeding it lets the thread's first view show its model and thinking at
once instead of an empty top bar that fills only once the subscription read the thread.

<a id="interface-NOTICE_DURATION_MS"></a>

**`NOTICE_DURATION_MS`** · `src/frontend/lib/client/state/liveThread.ts:73` · constant · ×0 files · ×0 uses

```ts
export const NOTICE_DURATION_MS
```

How long a live notice shows: the old Pi tab's toast time.

<a id="interface-errorLine"></a>

**`errorLine`** · `src/frontend/lib/client/state/liveThread.ts:143-146` · function · ×0 files · ×0 uses

```ts
export function errorLine(message: string): string
```

A failure as one short line: the thread shows `error` in a single notice row, never a page of text.
