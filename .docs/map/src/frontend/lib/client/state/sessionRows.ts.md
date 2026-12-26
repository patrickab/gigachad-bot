# `src/frontend/lib/client/state/sessionRows.ts`

Provides the rows of every agent session list, with status dots, unread marks, forks and search.

The sidebar, pickers, tab dots and notifications all show the user's agent threads. They share these lists, so status and unread marks agree everywhere.

Consumes:
- The thread list, transcript and search routes
- The live state of open threads, for the transcript of one that is loaded
- The thread socket's change signal and the platform's foreground signal
- The platform's storage, for read marks

Provides:
- Lists per filter that stay live while watched, and pin, rename, archive and delete that refresh them
- The result of an archive, restore or delete in the list of every session before its re-read answers
- A thread's whole transcript, without a request when the thread is held live and loaded
- A thread found by its Pi session id, also when it was imported from that session's file
- A content search that answers no hits, without a request, for a query under 2 characters

Invariants:
- A thread seen for the first time counts as read, so old threads do not all show as unread
- A running thread is never unread

State:
- Read marks (thread id to last read change time) in the platform's storage, synchronised between browser tabs
- One list per filter and the watcher count, in module memory

Facts:
- Pin and rename, and lists with a filter, show a change only once the re-read answers
- A finished change is written into the list before the lists are invalidated: a list without subscribers is then dropped, not left with a value nobody re-reads
- Read marks belong to the installation, not the account
- The storage is read on first use, because the platform is installed after this module loads
- The warm prompt-cache time is an estimate: 5 minutes after the last change
- A thread can be marked read only after a list has shown it
- Side-question forks never appear, the backend leaves them out
- The engine's thread search refuses a query under 2 characters

## Directory

- [`src/frontend/lib/client/state/`](../state.md)

## Imports

- [`src/frontend/lib/client/api/index.ts`](../api/index.ts.md)
- [`src/frontend/lib/client/setup.ts`](../setup.ts.md)
- [`src/frontend/lib/client/state/liveThread.ts`](liveThread.ts.md)
- [`src/frontend/lib/client/state/resource.ts`](resource.ts.md)
- [`src/frontend/lib/client/state/resources.ts`](resources.ts.md)
- [`src/frontend/lib/client/state/threadTypes.ts`](threadTypes.ts.md)
- [`src/frontend/lib/client/state/transcript.ts`](transcript.ts.md)
- [`src/frontend/lib/client/streams/threadSocket.ts`](../streams/threadSocket.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionRow`](#interface-SessionRow) | interface | ×9 | ×44 | One row of a session list: a thread. | `src/frontend/lib/client/state/sessionRows.ts:32-40` |
| [`SessionStatus`](#interface-SessionStatus) | interface | ×5 | ×14 | What a row's dot shows. | `src/frontend/lib/client/state/sessionRows.ts:57-68` |
| [`archiveSessionRow`](#interface-archiveSessionRow) | function | ×3 | ×3 |  | `src/frontend/lib/client/state/sessionRows.ts:401-407` |
| [`deleteSessionRow`](#interface-deleteSessionRow) | function | ×3 | ×3 |  | `src/frontend/lib/client/state/sessionRows.ts:409-413` |
| [`markThreadRead`](#interface-markThreadRead) | function | ×3 | ×3 | Clear the unread mark of `threadId`, e.g. while it is in view. | `src/frontend/lib/client/state/sessionRows.ts:173-178` |
| [`pinSessionRow`](#interface-pinSessionRow) | function | ×3 | ×3 |  | `src/frontend/lib/client/state/sessionRows.ts:369-385` |
| [`IDLE_SESSION_STATUS`](#interface-IDLE_SESSION_STATUS) | constant | ×2 | ×2 |  | `src/frontend/lib/client/state/sessionRows.ts:70` |
| [`searchSessionThreads`](#interface-searchSessionThreads) | function | ×2 | ×2 | Threads whose transcripts match `query`, none for a query too short for the engine, which would refuse it. | `src/frontend/lib/client/state/sessionRows.ts:433-436` |
| [`FactoryWork`](#interface-FactoryWork) | interface | ×1 | ×4 | What the factory does for a session that started waves: whether it builds one, and whether it reviews or merges one. | `src/frontend/lib/client/state/sessionRows.ts:51-54` |
| [`SessionNode`](#interface-SessionNode) | interface | ×1 | ×1 |  | `src/frontend/lib/client/state/sessionRows.ts:42-45` |
| [`WorkspaceJob`](#interface-WorkspaceJob) | type | ×1 | ×2 | The review or merge of a session's work that runs, or is due, without its agent. | `src/frontend/lib/client/state/sessionRows.ts:48` |
| [`currentReadMarks`](#interface-currentReadMarks) | function | ×1 | ×2 | Per thread id the `updatedAt` the user last read; the same object until the marks change. | `src/frontend/lib/client/state/sessionRows.ts:150-153` |
| [`observeSessionThreads`](#interface-observeSessionThreads) | function | ×1 | ×1 | Call `listener` with every thread of the list of every session each time it is read; keeps the list live. Returns the… | `src/frontend/lib/client/state/sessionRows.ts:339-352` |
| [`readSessionTranscript`](#interface-readSessionTranscript) | function | ×1 | ×1 | The newest page of `row`'s thread, an imported one's history before it when the page reaches the thread's start. | `src/frontend/lib/client/state/sessionRows.ts:420-430` |
| [`renameSessionRow`](#interface-renameSessionRow) | function | ×1 | ×1 | Names the session, also in Pi's terminal. | `src/frontend/lib/client/state/sessionRows.ts:388-391` |
| [`sessionForest`](#interface-sessionForest) | function | ×1 | ×1 | Forks nested under the thread they branched from, newest first; a fork whose parent is not in `rows` is a root. | `src/frontend/lib/client/state/sessionRows.ts:97-108` |
| [`sessionRowList`](#interface-sessionRowList) | function | ×1 | ×1 | The rows of `filter`, newest first. | `src/frontend/lib/client/state/sessionRows.ts:252-266` |
| [`sessionStatus`](#interface-sessionStatus) | function | ×1 | ×2 | The dot of `row`, given its read mark. An idle row's cache is warm for `PROMPT_CACHE_LIFETIME_MS` after its last change. | `src/frontend/lib/client/state/sessionRows.ts:117-128` |
| [`subscribeReadMarks`](#interface-subscribeReadMarks) | function | ×1 | ×1 | Call `listener` whenever the read marks change, here or in another app instance. Returns the unsubscribe. | `src/frontend/lib/client/state/sessionRows.ts:188-197` |
| [`threadOfSession`](#interface-threadOfSession) | function | ×1 | ×2 | The listed thread of Pi session `sessionId`: the thread with that id or imported from that file. Null when none is… | `src/frontend/lib/client/state/sessionRows.ts:360-364` |
| [`watchSessionRows`](#interface-watchSessionRows) | function | ×1 | ×1 | Keep every session row list live while anything watches; returns the stop. | `src/frontend/lib/client/state/sessionRows.ts:326-336` |
| [`PROMPT_CACHE_LIFETIME_MS`](#interface-PROMPT_CACHE_LIFETIME_MS) | constant | ×0 | ×0 | How long a provider likely keeps a prompt cached after a thread's last change: the shortest common lifetime… | `src/frontend/lib/client/state/sessionRows.ts:25` |
| [`UNTITLED_SESSION`](#interface-UNTITLED_SESSION) | constant | ×0 | ×0 | Shown for a row whose thread names no title. | `src/frontend/lib/client/state/sessionRows.ts:23` |
| [`importedSessionId`](#interface-importedSessionId) | function | ×0 | ×0 | The Pi session id of an imported thread's original file (`&lt;time>_&lt;id>.jsonl`, Pi and OMP alike), null when not imported. | `src/frontend/lib/client/state/sessionRows.ts:73-78` |
| [`isUnread`](#interface-isUnread) | function | ×0 | ×0 | Whether `thread` changed since the `updatedAt` the user last read (`readMark`); never while it runs or before a… | `src/frontend/lib/client/state/sessionRows.ts:111-114` |
| [`sessionRows`](#interface-sessionRows) | function | ×0 | ×0 | The rows of `threads`, newest first. | `src/frontend/lib/client/state/sessionRows.ts:92-94` |

<a id="interface-SessionRow"></a>

**`SessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:32-40` · interface · ×9 files · ×44 uses

```ts
export interface SessionRow
```

One row of a session list: a thread.

<a id="interface-SessionStatus"></a>

**`SessionStatus`** · `src/frontend/lib/client/state/sessionRows.ts:57-68` · interface · ×5 files · ×14 uses

```ts
export interface SessionStatus
```

What a row's dot shows.

<a id="interface-archiveSessionRow"></a>

**`archiveSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:401-407` · function · ×3 files · ×3 uses

```ts
export async function archiveSessionRow(row: SessionRow, archived: boolean): Promise<ThreadSummary>
```

<a id="interface-deleteSessionRow"></a>

**`deleteSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:409-413` · function · ×3 files · ×3 uses

```ts
export async function deleteSessionRow(row: SessionRow): Promise<ThreadSummary>
```

<a id="interface-markThreadRead"></a>

**`markThreadRead`** · `src/frontend/lib/client/state/sessionRows.ts:173-178` · function · ×3 files · ×3 uses

```ts
export function markThreadRead(threadId: string): void
```

Clear the unread mark of `threadId`, e.g. while it is in view.

<a id="interface-pinSessionRow"></a>

**`pinSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:369-385` · function · ×3 files · ×3 uses

```ts
export async function pinSessionRow(row: SessionRow, pinned: boolean): Promise<void>
```

<a id="interface-IDLE_SESSION_STATUS"></a>

**`IDLE_SESSION_STATUS`** · `src/frontend/lib/client/state/sessionRows.ts:70` · constant · ×2 files · ×2 uses

```ts
export const IDLE_SESSION_STATUS: SessionStatus
```

<a id="interface-searchSessionThreads"></a>

**`searchSessionThreads`** · `src/frontend/lib/client/state/sessionRows.ts:433-436` · function · ×2 files · ×2 uses

```ts
export async function searchSessionThreads(query: string, signal?: AbortSignal): Promise<ThreadSearchResult[]>
```

Threads whose transcripts match `query`, none for a query too short for the engine, which would refuse it.

<a id="interface-FactoryWork"></a>

**`FactoryWork`** · `src/frontend/lib/client/state/sessionRows.ts:51-54` · interface · ×1 files · ×4 uses

```ts
export interface FactoryWork
```

What the factory does for a session that started waves: whether it builds one, and whether it reviews or merges one.

<a id="interface-SessionNode"></a>

**`SessionNode`** · `src/frontend/lib/client/state/sessionRows.ts:42-45` · interface · ×1 files · ×1 uses

```ts
export interface SessionNode
```

<a id="interface-WorkspaceJob"></a>

**`WorkspaceJob`** · `src/frontend/lib/client/state/sessionRows.ts:48` · type · ×1 files · ×2 uses

```ts
export type WorkspaceJob
```

The review or merge of a session's work that runs, or is due, without its agent.

<a id="interface-currentReadMarks"></a>

**`currentReadMarks`** · `src/frontend/lib/client/state/sessionRows.ts:150-153` · function · ×1 files · ×2 uses

```ts
export function currentReadMarks(): Record<string, string>
```

Per thread id the `updatedAt` the user last read; the same object until the marks change.

<a id="interface-observeSessionThreads"></a>

**`observeSessionThreads`** · `src/frontend/lib/client/state/sessionRows.ts:339-352` · function · ×1 files · ×1 uses

```ts
export function observeSessionThreads(listener: (threads: ThreadSummary[]) => void): () => void
```

Call `listener` with every thread of the list of every session each time it is read; keeps the list live. Returns the stop.

<a id="interface-readSessionTranscript"></a>

**`readSessionTranscript`** · `src/frontend/lib/client/state/sessionRows.ts:420-430` · function · ×1 files · ×1 uses

```ts
export async function readSessionTranscript(row: SessionRow, signal?: AbortSignal): Promise<Transcript>
```

The newest page of `row`'s thread, an imported one's history before it when the page reaches the thread's start.

A thread held live and loaded (open in a tab) answers from its live state, without a request.

<a id="interface-renameSessionRow"></a>

**`renameSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:388-391` · function · ×1 files · ×1 uses

```ts
export async function renameSessionRow(row: SessionRow, title: string): Promise<void>
```

Names the session, also in Pi's terminal.

<a id="interface-sessionForest"></a>

**`sessionForest`** · `src/frontend/lib/client/state/sessionRows.ts:97-108` · function · ×1 files · ×1 uses

```ts
export function sessionForest(rows: readonly SessionRow[]): SessionNode[]
```

Forks nested under the thread they branched from, newest first; a fork whose parent is not in `rows` is a root.

<a id="interface-sessionRowList"></a>

**`sessionRowList`** · `src/frontend/lib/client/state/sessionRows.ts:252-266` · function · ×1 files · ×1 uses

```ts
export function sessionRowList(filter: ThreadListFilter = {}): Resource<SessionRow[]>
```

The rows of `filter`, newest first.

<a id="interface-sessionStatus"></a>

**`sessionStatus`** · `src/frontend/lib/client/state/sessionRows.ts:117-128` · function · ×1 files · ×2 uses

```ts
export function sessionStatus(row: SessionRow, readMark: string | undefined): SessionStatus
```

The dot of `row`, given its read mark. An idle row's cache is warm for `PROMPT_CACHE_LIFETIME_MS` after its last change.

<a id="interface-subscribeReadMarks"></a>

**`subscribeReadMarks`** · `src/frontend/lib/client/state/sessionRows.ts:188-197` · function · ×1 files · ×1 uses

```ts
export function subscribeReadMarks(listener: () => void): () => void
```

Call `listener` whenever the read marks change, here or in another app instance. Returns the unsubscribe.

<a id="interface-threadOfSession"></a>

**`threadOfSession`** · `src/frontend/lib/client/state/sessionRows.ts:360-364` · function · ×1 files · ×2 uses

```ts
export async function threadOfSession(sessionId: string): Promise<ThreadSummary | null>
```

The listed thread of Pi session `sessionId`: the thread with that id or imported from that file. Null when none is listed
(a factory agent's session, contract legacy-session-transcript).

<a id="interface-watchSessionRows"></a>

**`watchSessionRows`** · `src/frontend/lib/client/state/sessionRows.ts:326-336` · function · ×1 files · ×1 uses

```ts
export function watchSessionRows(): () => void
```

Keep every session row list live while anything watches; returns the stop.

<a id="interface-PROMPT_CACHE_LIFETIME_MS"></a>

**`PROMPT_CACHE_LIFETIME_MS`** · `src/frontend/lib/client/state/sessionRows.ts:25` · constant · ×0 files · ×0 uses

```ts
export const PROMPT_CACHE_LIFETIME_MS
```

How long a provider likely keeps a prompt cached after a thread's last change: the shortest common lifetime (Anthropic's 5 min).

<a id="interface-UNTITLED_SESSION"></a>

**`UNTITLED_SESSION`** · `src/frontend/lib/client/state/sessionRows.ts:23` · constant · ×0 files · ×0 uses

```ts
export const UNTITLED_SESSION
```

Shown for a row whose thread names no title.

<a id="interface-importedSessionId"></a>

**`importedSessionId`** · `src/frontend/lib/client/state/sessionRows.ts:73-78` · function · ×0 files · ×0 uses

```ts
export function importedSessionId(thread: Pick<ThreadSummary, "imported">): string | null
```

The Pi session id of an imported thread's original file (`<time>_<id>.jsonl`, Pi and OMP alike), null when not imported.

<a id="interface-isUnread"></a>

**`isUnread`** · `src/frontend/lib/client/state/sessionRows.ts:111-114` · function · ×0 files · ×0 uses

```ts
export function isUnread(thread: Pick<ThreadSummary, "status" | "updatedAt">, readMark: string | undefined): boolean
```

Whether `thread` changed since the `updatedAt` the user last read (`readMark`); never while it runs or before a baseline.

<a id="interface-sessionRows"></a>

**`sessionRows`** · `src/frontend/lib/client/state/sessionRows.ts:92-94` · function · ×0 files · ×0 uses

```ts
export function sessionRows(threads: readonly ThreadSummary[]): SessionRow[]
```

The rows of `threads`, newest first.
