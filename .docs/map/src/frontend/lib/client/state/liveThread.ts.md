# `src/frontend/lib/client/state/liveThread.ts`

Keeps one agent thread's transcript, status, notices and connection current for every view showing it.

Opening a thread view attaches to its shared state. That subscribes the thread on the page's socket, reads the transcript over HTTP once the socket asks for a reload and applies the events that arrive. After the last view lets go, a loaded thread stays subscribed for a while, so going back to it needs no read.

Consumes:
- The thread socket's events, reload requests and change signals
- The thread HTTP reads: summary, items, pending messages, context usage, imported history, UI parts and tool status
- The shared resource cache, which holds the UI parts and tool status
- The pure mapping of `transcript.ts`

Provides:
- One observable state per thread, shared by all its views; it counts as loaded once summary, items, pending messages, context usage (a failed usage read counts as none) and an imported thread's history were read, without waiting for UI parts and tool status
- The newest transcript page on opening, then the whole rest in one read: in the background once painted and the app is in view while a view asks for it, or at once when the reader needs it
- A re-read on request; the engine reports no removed items, so whoever removes turns must call it
- A revision that counts loads and ended turns
- Whether the thread's UI parts were read at least once, so a view can tell parts gained later as new
- One error line, cleared by the next success of the kind of read that caused it or by a successful reload

Invariants:
- Events that arrive during a reload, or while a failed one waits for its retry, are held and applied after it, replacing items by id, so none is lost or doubled
- An outdated answer is dropped: reload, summary and history reads by a generation counter, UI parts and tool status by their resources
- A new subscription forgets the UI parts and tool status of an earlier one before subscribing, and its end aborts their reads
- A waiting retry ends with a newer reload and when the thread is emptied

State:
- A module-level registry of threads; entries stay registered after release
- At most 4 loaded threads without a view rest subscribed for 10 minutes, then their state is emptied

Facts:
- "Once painted" means two display frames later, as a frame's callbacks run before its paint
- A thread showing an error is emptied at once on its last release instead of resting
- A reload after the whole transcript was loaded reads the whole transcript again
- A reload of a still running thread keeps what only events tell: the activity, a running call's output and the texts still being written
- A resting thread still applies arriving events to its state
- A thread whose subscription is refused or never stands gets no first reload
- An open dialog is neither read nor kept by a reload
- A reload that failed with a 5xx or without a connection is tried again after 0.5 s, doubled per failure up to 15 s
- Events are applied in one batch per display frame
- A new thread is seeded with its summary, so its first view is not empty
- An imported thread's history shows once every transcript page is loaded
- Every transcript read costs the engine the whole transcript, so the older items are fetched in one read, not page by page
- Usage sums count `turn.ended` on arrival, not with its frame's batch, else a held event is added to sums read after it
- An imported thread's history is only displayed: continuing the thread resumes from the copy made at import, without later terminal turns

## Directory

- [`src/frontend/lib/client/state/`](../state.md)

## Imports

- [`src/frontend/lib/client/api/index.ts`](../api/index.ts.md)
- [`src/frontend/lib/client/setup.ts`](../setup.ts.md)
- [`src/frontend/lib/client/state/resource.ts`](resource.ts.md)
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
| [`LiveThreadState`](#interface-LiveThreadState) | interface | ×21 | ×65 |  | `src/frontend/lib/client/state/liveThread.ts:27-42` |
| [`liveThread`](#interface-liveThread) | function | ×18 | ×23 |  | `src/frontend/lib/client/state/liveThread.ts:89-96` |
| [`LiveNotice`](#interface-LiveNotice) | interface | ×1 | ×1 | A notice shown live, as a toast: from the harness or a tool server. | `src/frontend/lib/client/state/liveThread.ts:20-25` |
| [`LiveThread`](#interface-LiveThread) | interface | ×1 | ×3 |  | `src/frontend/lib/client/state/liveThread.ts:44-54` |
| [`seedThreadSummary`](#interface-seedThreadSummary) | function | ×1 | ×1 | Show `summary`, e.g. of a thread just created, for its thread until the first read answers. | `src/frontend/lib/client/state/liveThread.ts:99-102` |
| [`NOTICE_DURATION_MS`](#interface-NOTICE_DURATION_MS) | constant | ×0 | ×0 |  | `src/frontend/lib/client/state/liveThread.ts:69` |
| [`dropRestingThreads`](#interface-dropRestingThreads) | function | ×0 | ×0 | Empty every thread that is kept live without a view. | `src/frontend/lib/client/state/liveThread.ts:85-87` |
| [`errorLine`](#interface-errorLine) | function | ×0 | ×0 | A failure as one short line, as the thread shows `error`. | `src/frontend/lib/client/state/liveThread.ts:159-162` |

<a id="interface-LiveThreadState"></a>

**`LiveThreadState`** · `src/frontend/lib/client/state/liveThread.ts:27-42` · interface · ×21 files · ×65 uses

```ts
export interface LiveThreadState
```

<a id="interface-liveThread"></a>

**`liveThread`** · `src/frontend/lib/client/state/liveThread.ts:89-96` · function · ×18 files · ×23 uses

```ts
export function liveThread(threadId: string): LiveThread
```

<a id="interface-LiveNotice"></a>

**`LiveNotice`** · `src/frontend/lib/client/state/liveThread.ts:20-25` · interface · ×1 files · ×1 uses

```ts
export interface LiveNotice
```

A notice shown live, as a toast: from the harness or a tool server.

<a id="interface-LiveThread"></a>

**`LiveThread`** · `src/frontend/lib/client/state/liveThread.ts:44-54` · interface · ×1 files · ×3 uses

```ts
export interface LiveThread
```

<a id="interface-seedThreadSummary"></a>

**`seedThreadSummary`** · `src/frontend/lib/client/state/liveThread.ts:99-102` · function · ×1 files · ×1 uses

```ts
export function seedThreadSummary(summary: ThreadSummary): void
```

Show `summary`, e.g. of a thread just created, for its thread until the first read answers.

<a id="interface-NOTICE_DURATION_MS"></a>

**`NOTICE_DURATION_MS`** · `src/frontend/lib/client/state/liveThread.ts:69` · constant · ×0 files · ×0 uses

```ts
export const NOTICE_DURATION_MS
```

<a id="interface-dropRestingThreads"></a>

**`dropRestingThreads`** · `src/frontend/lib/client/state/liveThread.ts:85-87` · function · ×0 files · ×0 uses

```ts
export function dropRestingThreads(): void
```

Empty every thread that is kept live without a view.

<a id="interface-errorLine"></a>

**`errorLine`** · `src/frontend/lib/client/state/liveThread.ts:159-162` · function · ×0 files · ×0 uses

```ts
export function errorLine(message: string): string
```

A failure as one short line, as the thread shows `error`.
