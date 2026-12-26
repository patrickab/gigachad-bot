# `src/frontend/lib/client/state/liveThread.ts`

Keeps one agent thread's transcript, status, notices and connection current for every view showing it.

Opening a thread view attaches to its shared state. That subscribes the thread on the page's socket, reads the transcript over HTTP and applies the events that arrive from then on. When the last view lets go, it unsubscribes and empties the state.

Consumes:
- The thread socket's events, reload requests and change signals
- The thread HTTP reads: summary, items, checkpoints, pending messages, context usage, history, UI parts and tool status
- The pure mapping of `transcript.ts`

Provides:
- One observable state per thread, shared by all its views
- A re-read on request, which a caller needs after a rewind because the engine announces no removed items; it resolves after its first attempt, also when that failed
- A revision that counts loads and ended turns, on which derived reads such as the context breakdown are read again
- The thread's usage sums are told of each ended turn, each later load and each reconnect
- Only the newest page of a transcript is read on opening; older pages come in front on request, one at a time or all that are left
- Once the reader scrolled up, the next older page is read without being shown, so asking for it shows it at once and the one after it is read

Invariants:
- Events that arrive during a reload, or while a failed one waits for its retry, are held and applied after it
- Each kind of read has a generation counter, and an outdated answer is dropped
- An ended turn is counted into the usage sums when it arrives, not with its batch, so it is never added to sums read after it
- A waiting retry ends with a newer reload and with the last release, so no timer outlives the holders
- At most one page is held ahead: a request for one older page takes it, awaiting it while on its way; a reload, a request for everything left and the last release discard it

State:
- A module-level registry of threads; entries stay registered after release, with their state reset

Facts:
- Events the socket never delivered are not detected: the transcript is read again only on a reload
- An open dialog is neither read nor kept by a reload: only a dialog event sets it again
- A reload that failed with a 5xx or without a connection is tried again after 0.5 s, doubled per failure up to 15 s; after a 4xx the thread stays unloaded until another reload succeeds
- A failed read of UI parts or tool status does not fail the reload: it only sets `error` and is not retried by itself
- A summary read clears `error` only after a socket error; the error of another failed read stays until a reload succeeds, except an older-page error that a later page read clears
- Events are applied in one batch per display frame, so a burst of deltas renders once
- 409 from checkpoints or pending messages means the harness lacks them and reads as none; a failed context-usage read is ignored
- Notices show for a fixed duration and come only from live events and tool notices, so a reload never repeats them
- An imported thread's history is read again on every summary change and shown once every transcript page is loaded
- A new or forked thread is seeded with its summary, so its first view is not empty while the subscription reads
- UI parts and tool status are kept across reloads and placed again, so they do not wait for their re-read
- The agent's activity is cleared while the connection is not open; the next subscription brings the current one
- Changes of a held page's items that arrive meanwhile are kept beside it and shown with it, because the transcript drops changes of items not loaded
- A failed read ahead shows no error and is not repeated by scrolling on until the reader asks for older items or a reload starts

## Directory

- [`src/frontend/lib/client/state/`](../state.md)

## Imports

- [`src/frontend/lib/client/api/index.ts`](../api/index.ts.md)
- [`src/frontend/lib/client/setup.ts`](../setup.ts.md)
- [`src/frontend/lib/client/state/threadTypes.ts`](threadTypes.ts.md)
- [`src/frontend/lib/client/state/threadUsage.ts`](threadUsage.ts.md)
- [`src/frontend/lib/client/state/transcript.ts`](transcript.ts.md)
- [`src/frontend/lib/client/streams/connection.ts`](../streams/connection.ts.md)
- [`src/frontend/lib/client/streams/threadSocket.ts`](../streams/threadSocket.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md)
- [`src/frontend/lib/store.ts`](../../store.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)
- [`src/frontend/lib/client/state/sessionRows.ts`](sessionRows.ts.md)
- [`src/frontend/lib/client/state/threadLists.ts`](threadLists.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LiveThreadState`](#interface-LiveThreadState) | interface | ×18 | ×47 |  | `src/frontend/lib/client/state/liveThread.ts:60-71` |
| [`liveThread`](#interface-liveThread) | function | ×13 | ×17 | The thread's live state, shared by every view of it. | `src/frontend/lib/client/state/liveThread.ts:107-114` |
| [`LiveNotice`](#interface-LiveNotice) | interface | ×1 | ×1 | A notice shown live, as a toast: from the harness or a tool server. | `src/frontend/lib/client/state/liveThread.ts:53-58` |
| [`LiveThread`](#interface-LiveThread) | interface | ×1 | ×1 |  | `src/frontend/lib/client/state/liveThread.ts:73-83` |
| [`seedThreadSummary`](#interface-seedThreadSummary) | function | ×1 | ×2 | Show `summary` for its thread until the first read answers, when none is read yet. | `src/frontend/lib/client/state/liveThread.ts:122-125` |
| [`NOTICE_DURATION_MS`](#interface-NOTICE_DURATION_MS) | constant | ×0 | ×0 | How long a live notice shows: the old Pi tab's toast time. | `src/frontend/lib/client/state/liveThread.ts:97` |
| [`errorLine`](#interface-errorLine) | function | ×0 | ×0 | A failure as one short line: the thread shows `error` in a single notice row, never a page of text. | `src/frontend/lib/client/state/liveThread.ts:183-186` |

<a id="interface-LiveThreadState"></a>

**`LiveThreadState`** · `src/frontend/lib/client/state/liveThread.ts:60-71` · interface · ×18 files · ×47 uses

```ts
export interface LiveThreadState
```

<a id="interface-liveThread"></a>

**`liveThread`** · `src/frontend/lib/client/state/liveThread.ts:107-114` · function · ×13 files · ×17 uses

```ts
export function liveThread(threadId: string): LiveThread
```

The thread's live state, shared by every view of it.

<a id="interface-LiveNotice"></a>

**`LiveNotice`** · `src/frontend/lib/client/state/liveThread.ts:53-58` · interface · ×1 files · ×1 uses

```ts
export interface LiveNotice
```

A notice shown live, as a toast: from the harness or a tool server.

<a id="interface-LiveThread"></a>

**`LiveThread`** · `src/frontend/lib/client/state/liveThread.ts:73-83` · interface · ×1 files · ×1 uses

```ts
export interface LiveThread
```

<a id="interface-seedThreadSummary"></a>

**`seedThreadSummary`** · `src/frontend/lib/client/state/liveThread.ts:122-125` · function · ×1 files · ×2 uses

```ts
export function seedThreadSummary(summary: ThreadSummary): void
```

Show `summary` for its thread until the first read answers, when none is read yet.

A thread just created or forked answers with its summary: seeding it lets the thread's first view show its model and thinking at
once instead of an empty top bar that fills only once the subscription read the thread.

<a id="interface-NOTICE_DURATION_MS"></a>

**`NOTICE_DURATION_MS`** · `src/frontend/lib/client/state/liveThread.ts:97` · constant · ×0 files · ×0 uses

```ts
export const NOTICE_DURATION_MS
```

How long a live notice shows: the old Pi tab's toast time.

<a id="interface-errorLine"></a>

**`errorLine`** · `src/frontend/lib/client/state/liveThread.ts:183-186` · function · ×0 files · ×0 uses

```ts
export function errorLine(message: string): string
```

A failure as one short line: the thread shows `error` in a single notice row, never a page of text.
