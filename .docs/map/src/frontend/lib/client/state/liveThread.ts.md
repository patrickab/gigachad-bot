# `src/frontend/lib/client/state/liveThread.ts`

Keeps one agent thread's transcript, status, notices and connection current for every view showing it.

Opening a thread view attaches to its shared state. That subscribes the thread on the page's socket, reads the transcript over HTTP once the socket asks for a reload and applies the events that arrive. After the last view lets go, a loaded thread stays subscribed for a while, so going back to it needs no read.

Consumes:
- The thread socket's events, reload requests and change signals
- The thread HTTP reads: summary, items, checkpoints, pending messages, context usage, history, UI parts and tool status
- The pure mapping of `transcript.ts`

Provides:
- One observable state per thread, shared by all its views; it counts as loaded only after summary, items, checkpoints, pending messages and context usage were all read
- The newest transcript page on opening, then the whole rest in one read: in the background about 1 s later while a view asks for it, or at once when the reader needs it
- A re-read on request, which a caller needs after a rewind
- A revision that counts loads and ended turns

Invariants:
- Events that arrive during a reload, or while a failed one waits for its retry, are held and applied after it
- Each kind of read has a generation counter, and an outdated answer is dropped
- A waiting retry ends with a newer reload and with the last release

State:
- A module-level registry of threads; entries stay registered after release
- At most 4 loaded threads without a view rest subscribed for 10 minutes, then their state is emptied

Facts:
- A thread with a load error is emptied at once on its last release instead of resting
- A reload after the whole transcript was loaded reads the whole transcript again
- A resting thread still applies arriving events to its state
- A thread whose subscription is refused or never stands gets no first reload
- An open dialog is neither read nor kept by a reload
- A reload that failed with a 5xx or without a connection is tried again after 0.5 s, doubled per failure up to 15 s
- Events are applied in one batch per display frame
- A new or forked thread is seeded with its summary, so its first view is not empty
- An imported thread's history shows once every transcript page is loaded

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
| [`LiveThreadState`](#interface-LiveThreadState) | interface | ×19 | ×62 |  | `src/frontend/lib/client/state/liveThread.ts:65-76` |
| [`liveThread`](#interface-liveThread) | function | ×17 | ×21 | The thread's live state, shared by every view of it. | `src/frontend/lib/client/state/liveThread.ts:125-132` |
| [`LiveNotice`](#interface-LiveNotice) | interface | ×1 | ×1 | A notice shown live, as a toast: from the harness or a tool server. | `src/frontend/lib/client/state/liveThread.ts:58-63` |
| [`LiveThread`](#interface-LiveThread) | interface | ×1 | ×1 |  | `src/frontend/lib/client/state/liveThread.ts:78-88` |
| [`seedThreadSummary`](#interface-seedThreadSummary) | function | ×1 | ×2 | Show `summary` for its thread until the first read answers, when none is read yet. | `src/frontend/lib/client/state/liveThread.ts:140-143` |
| [`NOTICE_DURATION_MS`](#interface-NOTICE_DURATION_MS) | constant | ×0 | ×0 | How long a live notice shows: the old Pi tab's toast time. | `src/frontend/lib/client/state/liveThread.ts:101` |
| [`dropRestingThreads`](#interface-dropRestingThreads) | function | ×0 | ×0 | Empty every resting thread, as if each had rested too long. | `src/frontend/lib/client/state/liveThread.ts:120-122` |
| [`errorLine`](#interface-errorLine) | function | ×0 | ×0 | A failure as one short line: the thread shows `error` in a single notice row, never a page of text. | `src/frontend/lib/client/state/liveThread.ts:201-204` |

<a id="interface-LiveThreadState"></a>

**`LiveThreadState`** · `src/frontend/lib/client/state/liveThread.ts:65-76` · interface · ×19 files · ×62 uses

```ts
export interface LiveThreadState
```

<a id="interface-liveThread"></a>

**`liveThread`** · `src/frontend/lib/client/state/liveThread.ts:125-132` · function · ×17 files · ×21 uses

```ts
export function liveThread(threadId: string): LiveThread
```

The thread's live state, shared by every view of it.

<a id="interface-LiveNotice"></a>

**`LiveNotice`** · `src/frontend/lib/client/state/liveThread.ts:58-63` · interface · ×1 files · ×1 uses

```ts
export interface LiveNotice
```

A notice shown live, as a toast: from the harness or a tool server.

<a id="interface-LiveThread"></a>

**`LiveThread`** · `src/frontend/lib/client/state/liveThread.ts:78-88` · interface · ×1 files · ×1 uses

```ts
export interface LiveThread
```

<a id="interface-seedThreadSummary"></a>

**`seedThreadSummary`** · `src/frontend/lib/client/state/liveThread.ts:140-143` · function · ×1 files · ×2 uses

```ts
export function seedThreadSummary(summary: ThreadSummary): void
```

Show `summary` for its thread until the first read answers, when none is read yet.

A thread just created or forked answers with its summary: seeding it lets the thread's first view show its model and thinking at
once instead of an empty top bar that fills only once the subscription read the thread.

<a id="interface-NOTICE_DURATION_MS"></a>

**`NOTICE_DURATION_MS`** · `src/frontend/lib/client/state/liveThread.ts:101` · constant · ×0 files · ×0 uses

```ts
export const NOTICE_DURATION_MS
```

How long a live notice shows: the old Pi tab's toast time.

<a id="interface-dropRestingThreads"></a>

**`dropRestingThreads`** · `src/frontend/lib/client/state/liveThread.ts:120-122` · function · ×0 files · ×0 uses

```ts
export function dropRestingThreads(): void
```

Empty every resting thread, as if each had rested too long.

<a id="interface-errorLine"></a>

**`errorLine`** · `src/frontend/lib/client/state/liveThread.ts:201-204` · function · ×0 files · ×0 uses

```ts
export function errorLine(message: string): string
```

A failure as one short line: the thread shows `error` in a single notice row, never a page of text.
