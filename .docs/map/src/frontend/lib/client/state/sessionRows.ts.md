# `src/frontend/lib/client/state/sessionRows.ts`

Provides the rows of every agent session list, with status dots, unread marks, forks and search.

The sidebar, pickers, tab dots and notifications all show the user's agent threads. They share this one list, so status and unread marks agree everywhere.

Consumes:
- The thread list, transcript and search routes
- The live state of open threads, for the transcript of one that is loaded
- The data layer's thread change notices, which follow the thread socket only with host access, and the platform's foreground signal
- The platform's storage, for read marks

Provides:
- One list of all listed threads that stays live while watched; a change re-reads only the changed threads where that is enough
- Archive, restore, delete and pin show in the list before its re-read answers
- A thread's newest transcript page, without a request when the thread is held live and loaded
- A thread found by its Pi session id, also when imported from that session's file
- A content search that answers no hits, without a request, for a query under 2 characters

Invariants:
- A thread seen for the first time counts as read
- A running thread is never unread

State:
- Read marks (thread id to last read change time) in the platform's storage, synchronised between browser tabs
- The threads as last answered, the changed and outdated marks and the watcher count, in module memory

Facts:
- The whole list is read after a socket open, a resource reset, a foreground, an archive or delete, a lost last watcher, more than 20 changed threads, or a change touching an unknown or imported thread
- The thread list is not paged
- Read marks belong to the installation, not the account
- The warm prompt-cache time is an estimate: 5 minutes after the last change
- Side-question forks never appear

## Directory

- [`src/frontend/lib/client/state/`](../state.md)

## Imports

- [`src/frontend/lib/client/api/index.ts`](../api/index.ts.md)
- [`src/frontend/lib/client/setup.ts`](../setup.ts.md)
- [`src/frontend/lib/client/state/liveThread.ts`](liveThread.ts.md)
- [`src/frontend/lib/client/state/resource.ts`](resource.ts.md)
- [`src/frontend/lib/client/state/resources.ts`](resources.ts.md)
- [`src/frontend/lib/client/state/threadChanges.ts`](threadChanges.ts.md)
- [`src/frontend/lib/client/state/threadTypes.ts`](threadTypes.ts.md)
- [`src/frontend/lib/client/state/transcript.ts`](transcript.ts.md)
- [`src/frontend/lib/client/streams/threadSocket.ts`](../streams/threadSocket.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionRow`](#interface-SessionRow) | interface | ×14 | ×60 | One row of a session list: a thread. | `src/frontend/lib/client/state/sessionRows.ts:25-33` |
| [`SessionStatus`](#interface-SessionStatus) | interface | ×7 | ×18 | What a row's dot shows. | `src/frontend/lib/client/state/sessionRows.ts:50-67` |
| [`archiveSessionRow`](#interface-archiveSessionRow) | function | ×3 | ×3 |  | `src/frontend/lib/client/state/sessionRows.ts:287-293` |
| [`markThreadRead`](#interface-markThreadRead) | function | ×3 | ×3 | Record that the user reads `threadId` now, e.g. while it is in view; shown at once and on all their devices. | `src/frontend/lib/client/state/sessionRows.ts:240-252` |
| [`pinSessionRow`](#interface-pinSessionRow) | function | ×3 | ×3 |  | `src/frontend/lib/client/state/sessionRows.ts:257-272` |
| [`deleteSessionRow`](#interface-deleteSessionRow) | function | ×2 | ×2 |  | `src/frontend/lib/client/state/sessionRows.ts:295-299` |
| [`searchSessionThreads`](#interface-searchSessionThreads) | function | ×2 | ×2 | Threads whose transcripts match `query`, none for a query too short for the engine, which would refuse it. | `src/frontend/lib/client/state/sessionRows.ts:315-318` |
| [`sessionRowsResource`](#interface-sessionRowsResource) | constant | ×2 | ×3 | The rows of every session, newest first. A change re-reads the changed threads only. | `src/frontend/lib/client/state/sessionRows.ts:167` |
| [`sessionStatus`](#interface-sessionStatus) | function | ×2 | ×2 | The dot of `row`. An idle row's cache is warm for `PROMPT_CACHE_LIFETIME_MS` after its last change. | `src/frontend/lib/client/state/sessionRows.ts:116-128` |
| [`FactoryWork`](#interface-FactoryWork) | interface | ×1 | ×8 | What the factory does for a session that started waves: whether it builds one, and whether it reviews or merges one. | `src/frontend/lib/client/state/sessionRows.ts:44-47` |
| [`IDLE_SESSION_STATUS`](#interface-IDLE_SESSION_STATUS) | constant | ×1 | ×1 |  | `src/frontend/lib/client/state/sessionRows.ts:69` |
| [`SessionNode`](#interface-SessionNode) | interface | ×1 | ×1 |  | `src/frontend/lib/client/state/sessionRows.ts:35-38` |
| [`WorkspaceJob`](#interface-WorkspaceJob) | type | ×1 | ×1 | The review or merge of a session's work that runs, or is due, without its agent. | `src/frontend/lib/client/state/sessionRows.ts:41` |
| [`observeSessionThreads`](#interface-observeSessionThreads) | function | ×1 | ×1 | Call `listener` with every thread of the list of every session each time it is read; keeps the list live. Returns the… | `src/frontend/lib/client/state/sessionRows.ts:215-227` |
| [`readSessionTranscript`](#interface-readSessionTranscript) | function | ×1 | ×1 | The newest page of `row`'s thread, or all that is loaded while it is held live. An imported thread's history leads it… | `src/frontend/lib/client/state/sessionRows.ts:302-312` |
| [`renameSessionRow`](#interface-renameSessionRow) | function | ×1 | ×1 | Names the session, also in Pi's terminal. | `src/frontend/lib/client/state/sessionRows.ts:275-278` |
| [`sessionForest`](#interface-sessionForest) | function | ×1 | ×1 | Forks nested under the thread they branched from, newest first; a fork whose parent is not in `rows` is a root. | `src/frontend/lib/client/state/sessionRows.ts:96-107` |
| [`threadOfSession`](#interface-threadOfSession) | function | ×1 | ×2 | The listed thread of Pi session `sessionId`: the thread with that id or imported from that file. Null when none is… | `src/frontend/lib/client/state/sessionRows.ts:230-234` |
| [`watchSessionRows`](#interface-watchSessionRows) | function | ×1 | ×1 | Keep the session rows live while anything watches; returns the stop. | `src/frontend/lib/client/state/sessionRows.ts:202-212` |
| [`PROMPT_CACHE_LIFETIME_MS`](#interface-PROMPT_CACHE_LIFETIME_MS) | constant | ×0 | ×0 | How long a provider likely keeps a prompt cached after a thread's last change: the shortest common lifetime. | `src/frontend/lib/client/state/sessionRows.ts:17` |
| [`UNTITLED_SESSION`](#interface-UNTITLED_SESSION) | constant | ×0 | ×0 | Shown for a row whose thread names no title. | `src/frontend/lib/client/state/sessionRows.ts:15` |
| [`importedSessionId`](#interface-importedSessionId) | function | ×0 | ×0 | The Pi session id of an imported thread's original file (`&lt;time>_&lt;id>.jsonl`, Pi and OMP alike), null when not imported. | `src/frontend/lib/client/state/sessionRows.ts:72-77` |
| [`isUnread`](#interface-isUnread) | function | ×0 | ×0 | Whether `thread` changed since the user last read it; never while it runs. | `src/frontend/lib/client/state/sessionRows.ts:110-113` |
| [`sessionRows`](#interface-sessionRows) | function | ×0 | ×0 | The rows of `threads`, newest first. | `src/frontend/lib/client/state/sessionRows.ts:91-93` |

<a id="interface-SessionRow"></a>

**`SessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:25-33` · interface · ×14 files · ×60 uses

```ts
export interface SessionRow
```

One row of a session list: a thread.

<a id="interface-SessionStatus"></a>

**`SessionStatus`** · `src/frontend/lib/client/state/sessionRows.ts:50-67` · interface · ×7 files · ×18 uses

```ts
export interface SessionStatus
```

What a row's dot shows.

<a id="interface-archiveSessionRow"></a>

**`archiveSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:287-293` · function · ×3 files · ×3 uses

```ts
export async function archiveSessionRow(row: SessionRow, archived: boolean): Promise<ThreadSummary>
```

<a id="interface-markThreadRead"></a>

**`markThreadRead`** · `src/frontend/lib/client/state/sessionRows.ts:240-252` · function · ×3 files · ×3 uses

```ts
export function markThreadRead(threadId: string): void
```

Record that the user reads `threadId` now, e.g. while it is in view; shown at once and on all their devices.

<a id="interface-pinSessionRow"></a>

**`pinSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:257-272` · function · ×3 files · ×3 uses

```ts
export async function pinSessionRow(row: SessionRow, pinned: boolean): Promise<void>
```

<a id="interface-deleteSessionRow"></a>

**`deleteSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:295-299` · function · ×2 files · ×2 uses

```ts
export async function deleteSessionRow(row: SessionRow): Promise<ThreadSummary>
```

<a id="interface-searchSessionThreads"></a>

**`searchSessionThreads`** · `src/frontend/lib/client/state/sessionRows.ts:315-318` · function · ×2 files · ×2 uses

```ts
export async function searchSessionThreads(query: string, signal?: AbortSignal): Promise<ThreadSearchResult[]>
```

Threads whose transcripts match `query`, none for a query too short for the engine, which would refuse it.

<a id="interface-sessionRowsResource"></a>

**`sessionRowsResource`** · `src/frontend/lib/client/state/sessionRows.ts:167` · constant · ×2 files · ×3 uses

```ts
export const sessionRowsResource
```

The rows of every session, newest first. A change re-reads the changed threads only.

<a id="interface-sessionStatus"></a>

**`sessionStatus`** · `src/frontend/lib/client/state/sessionRows.ts:116-128` · function · ×2 files · ×2 uses

```ts
export function sessionStatus(row: SessionRow): SessionStatus
```

The dot of `row`. An idle row's cache is warm for `PROMPT_CACHE_LIFETIME_MS` after its last change.

<a id="interface-FactoryWork"></a>

**`FactoryWork`** · `src/frontend/lib/client/state/sessionRows.ts:44-47` · interface · ×1 files · ×8 uses

```ts
export interface FactoryWork
```

What the factory does for a session that started waves: whether it builds one, and whether it reviews or merges one.

<a id="interface-IDLE_SESSION_STATUS"></a>

**`IDLE_SESSION_STATUS`** · `src/frontend/lib/client/state/sessionRows.ts:69` · constant · ×1 files · ×1 uses

```ts
export const IDLE_SESSION_STATUS: SessionStatus
```

<a id="interface-SessionNode"></a>

**`SessionNode`** · `src/frontend/lib/client/state/sessionRows.ts:35-38` · interface · ×1 files · ×1 uses

```ts
export interface SessionNode
```

<a id="interface-WorkspaceJob"></a>

**`WorkspaceJob`** · `src/frontend/lib/client/state/sessionRows.ts:41` · type · ×1 files · ×1 uses

```ts
export type WorkspaceJob
```

The review or merge of a session's work that runs, or is due, without its agent.

<a id="interface-observeSessionThreads"></a>

**`observeSessionThreads`** · `src/frontend/lib/client/state/sessionRows.ts:215-227` · function · ×1 files · ×1 uses

```ts
export function observeSessionThreads(listener: (threads: ThreadSummary[]) => void): () => void
```

Call `listener` with every thread of the list of every session each time it is read; keeps the list live. Returns the stop.

<a id="interface-readSessionTranscript"></a>

**`readSessionTranscript`** · `src/frontend/lib/client/state/sessionRows.ts:302-312` · function · ×1 files · ×1 uses

```ts
export async function readSessionTranscript(row: SessionRow, signal?: AbortSignal): Promise<Transcript>
```

The newest page of `row`'s thread, or all that is loaded while it is held live. An imported thread's history leads it once the page reaches the thread's start.

<a id="interface-renameSessionRow"></a>

**`renameSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:275-278` · function · ×1 files · ×1 uses

```ts
export async function renameSessionRow(row: SessionRow, title: string): Promise<void>
```

Names the session, also in Pi's terminal.

<a id="interface-sessionForest"></a>

**`sessionForest`** · `src/frontend/lib/client/state/sessionRows.ts:96-107` · function · ×1 files · ×1 uses

```ts
export function sessionForest(rows: readonly SessionRow[]): SessionNode[]
```

Forks nested under the thread they branched from, newest first; a fork whose parent is not in `rows` is a root.

<a id="interface-threadOfSession"></a>

**`threadOfSession`** · `src/frontend/lib/client/state/sessionRows.ts:230-234` · function · ×1 files · ×2 uses

```ts
export async function threadOfSession(sessionId: string): Promise<ThreadSummary | null>
```

The listed thread of Pi session `sessionId`: the thread with that id or imported from that file. Null when none is listed, e.g. for a factory agent's session.

<a id="interface-watchSessionRows"></a>

**`watchSessionRows`** · `src/frontend/lib/client/state/sessionRows.ts:202-212` · function · ×1 files · ×1 uses

```ts
export function watchSessionRows(): () => void
```

Keep the session rows live while anything watches; returns the stop.

<a id="interface-PROMPT_CACHE_LIFETIME_MS"></a>

**`PROMPT_CACHE_LIFETIME_MS`** · `src/frontend/lib/client/state/sessionRows.ts:17` · constant · ×0 files · ×0 uses

```ts
export const PROMPT_CACHE_LIFETIME_MS
```

How long a provider likely keeps a prompt cached after a thread's last change: the shortest common lifetime.

<a id="interface-UNTITLED_SESSION"></a>

**`UNTITLED_SESSION`** · `src/frontend/lib/client/state/sessionRows.ts:15` · constant · ×0 files · ×0 uses

```ts
export const UNTITLED_SESSION
```

Shown for a row whose thread names no title.

<a id="interface-importedSessionId"></a>

**`importedSessionId`** · `src/frontend/lib/client/state/sessionRows.ts:72-77` · function · ×0 files · ×0 uses

```ts
export function importedSessionId(thread: Pick<ThreadSummary, "imported">): string | null
```

The Pi session id of an imported thread's original file (`<time>_<id>.jsonl`, Pi and OMP alike), null when not imported.

<a id="interface-isUnread"></a>

**`isUnread`** · `src/frontend/lib/client/state/sessionRows.ts:110-113` · function · ×0 files · ×0 uses

```ts
export function isUnread({ status, updatedAt, readAt }: Pick<ThreadSummary, "status" | "updatedAt" | "readAt">): boolean
```

Whether `thread` changed since the user last read it; never while it runs.

<a id="interface-sessionRows"></a>

**`sessionRows`** · `src/frontend/lib/client/state/sessionRows.ts:91-93` · function · ×0 files · ×0 uses

```ts
export function sessionRows(threads: readonly ThreadSummary[]): SessionRow[]
```

The rows of `threads`, newest first.
