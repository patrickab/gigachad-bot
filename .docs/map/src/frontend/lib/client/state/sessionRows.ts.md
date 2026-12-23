# `src/frontend/lib/client/state/sessionRows.ts`

Builds the rows of every Pi session list from the user's threads, with read marks and live list resources.

Rows carry the thread's own `cwd`, copied verbatim from the summary; nothing here resolves a worktree to a repository. Grouping by checkout happens later in `features/pi/usePiSidebar`. Every row is a thread: pin, archive, delete and preview act on the row's thread, and nothing here imports session files.

Consumes:
- fetchThreads (`GET /api/threads`) with an optional `{cwd, archived}` filter
- fetchThreadItems, fetchThreadHistory, pinThread, archiveThread, deleteThread, searchThreads
- threadSocket `threads_changed` and resync frames, and the app returning to the foreground
- platform storage for read marks (`thread-read-marks`)

Provides:
- sessionRows, sessionForest (forks nested under their parent), sessionStatus, isUnread, importedSessionId
- sessionRowList(filter), watchSessionRows, observeSessionThreads
- threadOfSession, pin/archive/deleteSessionRow, readSessionTranscript, searchSessionThreads

Invariants:
- A row's `key` is its thread id and its `cwd` is `thread.cwd`, unchanged
- Every list is keyed by the filter's JSON (`cwd`, `archived`) and re-read on `threads_changed`, socket resync and foreground
- threadOfSession answers only a listed thread (by thread id or by the session id of its imported file, read by importedSessionId from thread.imported.path), else null; it makes no request beyond the list read
- readSessionTranscript of a thread with `imported` also reads /history

Facts:
- No caller in the frontend passes a `cwd` filter today: every list is read with `{}`

## Directory

- [`src/frontend/lib/client/state/`](../state.md)

## Imports

- [`src/frontend/lib/client/api/index.ts`](../api/index.ts.md)
- [`src/frontend/lib/client/setup.ts`](../setup.ts.md)
- [`src/frontend/lib/client/state/resource.ts`](resource.ts.md)
- [`src/frontend/lib/client/state/threadTypes.ts`](threadTypes.ts.md)
- [`src/frontend/lib/client/state/transcript.ts`](transcript.ts.md)
- [`src/frontend/lib/client/streams/threadSocket.ts`](../streams/threadSocket.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionRow`](#interface-SessionRow) | interface | ×5 | ×32 | One row of a session list: a thread. | `src/frontend/lib/client/state/sessionRows.ts:26-34` |
| [`SessionStatus`](#interface-SessionStatus) | interface | ×4 | ×10 | What a row's dot shows. | `src/frontend/lib/client/state/sessionRows.ts:42-49` |
| [`deleteSessionRow`](#interface-deleteSessionRow) | function | ×2 | ×2 |  | `src/frontend/lib/client/state/sessionRows.ts:275-279` |
| [`markThreadRead`](#interface-markThreadRead) | function | ×2 | ×2 | Clear the unread mark of `threadId`, e.g. while it is in view. | `src/frontend/lib/client/state/sessionRows.ts:154-159` |
| [`IDLE_SESSION_STATUS`](#interface-IDLE_SESSION_STATUS) | constant | ×1 | ×1 |  | `src/frontend/lib/client/state/sessionRows.ts:51` |
| [`SessionNode`](#interface-SessionNode) | interface | ×1 | ×1 |  | `src/frontend/lib/client/state/sessionRows.ts:36-39` |
| [`archiveSessionRow`](#interface-archiveSessionRow) | function | ×1 | ×2 |  | `src/frontend/lib/client/state/sessionRows.ts:269-273` |
| [`currentReadMarks`](#interface-currentReadMarks) | function | ×1 | ×2 | Per thread id the `updatedAt` the user last read; the same object until the marks change. | `src/frontend/lib/client/state/sessionRows.ts:131-134` |
| [`observeSessionThreads`](#interface-observeSessionThreads) | function | ×1 | ×1 | Call `listener` with every thread of the list of every session each time it is read; keeps the list live. Returns the… | `src/frontend/lib/client/state/sessionRows.ts:237-250` |
| [`pinSessionRow`](#interface-pinSessionRow) | function | ×1 | ×1 |  | `src/frontend/lib/client/state/sessionRows.ts:264-267` |
| [`readSessionTranscript`](#interface-readSessionTranscript) | function | ×1 | ×1 | The whole transcript of `row`'s thread, an imported one's history before it. | `src/frontend/lib/client/state/sessionRows.ts:282-289` |
| [`searchSessionThreads`](#interface-searchSessionThreads) | function | ×1 | ×1 | Threads whose transcripts match `query`, none for a blank query. | `src/frontend/lib/client/state/sessionRows.ts:292-295` |
| [`sessionForest`](#interface-sessionForest) | function | ×1 | ×1 | Forks nested under the thread they branched from, newest first; a fork whose parent is not in `rows` is a root. | `src/frontend/lib/client/state/sessionRows.ts:78-89` |
| [`sessionRowList`](#interface-sessionRowList) | function | ×1 | ×1 | The rows of `filter`, newest first. | `src/frontend/lib/client/state/sessionRows.ts:198-206` |
| [`sessionStatus`](#interface-sessionStatus) | function | ×1 | ×2 | The dot of `row`, given its read mark. An idle row's cache is warm for `PROMPT_CACHE_LIFETIME_MS` after its last change. | `src/frontend/lib/client/state/sessionRows.ts:98-109` |
| [`subscribeReadMarks`](#interface-subscribeReadMarks) | function | ×1 | ×1 | Call `listener` whenever the read marks change, here or in another app instance. Returns the unsubscribe. | `src/frontend/lib/client/state/sessionRows.ts:169-178` |
| [`threadOfSession`](#interface-threadOfSession) | function | ×1 | ×2 | The listed thread of Pi session `sessionId`: the thread with that id or imported from that file. Null when none is… | `src/frontend/lib/client/state/sessionRows.ts:258-262` |
| [`watchSessionRows`](#interface-watchSessionRows) | function | ×1 | ×1 | Keep every session row list live while anything watches; returns the stop. | `src/frontend/lib/client/state/sessionRows.ts:225-234` |
| [`PROMPT_CACHE_LIFETIME_MS`](#interface-PROMPT_CACHE_LIFETIME_MS) | constant | ×0 | ×0 | How long a provider likely keeps a prompt cached after a thread's last change: the shortest common lifetime… | `src/frontend/lib/client/state/sessionRows.ts:21` |
| [`UNTITLED_SESSION`](#interface-UNTITLED_SESSION) | constant | ×0 | ×0 | Shown for a row whose thread names no title. | `src/frontend/lib/client/state/sessionRows.ts:19` |
| [`importedSessionId`](#interface-importedSessionId) | function | ×0 | ×0 | The Pi session id of an imported thread's original file (`&lt;time>_&lt;id>.jsonl`, Pi and OMP alike), null when not imported. | `src/frontend/lib/client/state/sessionRows.ts:54-59` |
| [`isUnread`](#interface-isUnread) | function | ×0 | ×0 | Whether `thread` changed since the `updatedAt` the user last read (`readMark`); never while it runs or before a… | `src/frontend/lib/client/state/sessionRows.ts:92-95` |
| [`sessionRows`](#interface-sessionRows) | function | ×0 | ×0 | The rows of `threads`, newest first. | `src/frontend/lib/client/state/sessionRows.ts:73-75` |

<a id="interface-SessionRow"></a>

**`SessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:26-34` · interface · ×5 files · ×32 uses

```ts
export interface SessionRow
```

One row of a session list: a thread.

<a id="interface-SessionStatus"></a>

**`SessionStatus`** · `src/frontend/lib/client/state/sessionRows.ts:42-49` · interface · ×4 files · ×10 uses

```ts
export interface SessionStatus
```

What a row's dot shows.

<a id="interface-deleteSessionRow"></a>

**`deleteSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:275-279` · function · ×2 files · ×2 uses

```ts
export async function deleteSessionRow(row: SessionRow): Promise<ThreadSummary>
```

<a id="interface-markThreadRead"></a>

**`markThreadRead`** · `src/frontend/lib/client/state/sessionRows.ts:154-159` · function · ×2 files · ×2 uses

```ts
export function markThreadRead(threadId: string): void
```

Clear the unread mark of `threadId`, e.g. while it is in view.

<a id="interface-IDLE_SESSION_STATUS"></a>

**`IDLE_SESSION_STATUS`** · `src/frontend/lib/client/state/sessionRows.ts:51` · constant · ×1 files · ×1 uses

```ts
export const IDLE_SESSION_STATUS: SessionStatus
```

<a id="interface-SessionNode"></a>

**`SessionNode`** · `src/frontend/lib/client/state/sessionRows.ts:36-39` · interface · ×1 files · ×1 uses

```ts
export interface SessionNode
```

<a id="interface-archiveSessionRow"></a>

**`archiveSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:269-273` · function · ×1 files · ×2 uses

```ts
export async function archiveSessionRow(row: SessionRow, archived: boolean): Promise<ThreadSummary>
```

<a id="interface-currentReadMarks"></a>

**`currentReadMarks`** · `src/frontend/lib/client/state/sessionRows.ts:131-134` · function · ×1 files · ×2 uses

```ts
export function currentReadMarks(): Record<string, string>
```

Per thread id the `updatedAt` the user last read; the same object until the marks change.

<a id="interface-observeSessionThreads"></a>

**`observeSessionThreads`** · `src/frontend/lib/client/state/sessionRows.ts:237-250` · function · ×1 files · ×1 uses

```ts
export function observeSessionThreads(listener: (threads: ThreadSummary[]) => void): () => void
```

Call `listener` with every thread of the list of every session each time it is read; keeps the list live. Returns the stop.

<a id="interface-pinSessionRow"></a>

**`pinSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:264-267` · function · ×1 files · ×1 uses

```ts
export async function pinSessionRow(row: SessionRow, pinned: boolean): Promise<void>
```

<a id="interface-readSessionTranscript"></a>

**`readSessionTranscript`** · `src/frontend/lib/client/state/sessionRows.ts:282-289` · function · ×1 files · ×1 uses

```ts
export async function readSessionTranscript(row: SessionRow, signal?: AbortSignal): Promise<Transcript>
```

The whole transcript of `row`'s thread, an imported one's history before it.

<a id="interface-searchSessionThreads"></a>

**`searchSessionThreads`** · `src/frontend/lib/client/state/sessionRows.ts:292-295` · function · ×1 files · ×1 uses

```ts
export async function searchSessionThreads(query: string, signal?: AbortSignal): Promise<ThreadSearchResult[]>
```

Threads whose transcripts match `query`, none for a blank query.

<a id="interface-sessionForest"></a>

**`sessionForest`** · `src/frontend/lib/client/state/sessionRows.ts:78-89` · function · ×1 files · ×1 uses

```ts
export function sessionForest(rows: readonly SessionRow[]): SessionNode[]
```

Forks nested under the thread they branched from, newest first; a fork whose parent is not in `rows` is a root.

<a id="interface-sessionRowList"></a>

**`sessionRowList`** · `src/frontend/lib/client/state/sessionRows.ts:198-206` · function · ×1 files · ×1 uses

```ts
export function sessionRowList(filter: ThreadListFilter = {}): Resource<SessionRow[]>
```

The rows of `filter`, newest first.

<a id="interface-sessionStatus"></a>

**`sessionStatus`** · `src/frontend/lib/client/state/sessionRows.ts:98-109` · function · ×1 files · ×2 uses

```ts
export function sessionStatus(row: SessionRow, readMark: string | undefined): SessionStatus
```

The dot of `row`, given its read mark. An idle row's cache is warm for `PROMPT_CACHE_LIFETIME_MS` after its last change.

<a id="interface-subscribeReadMarks"></a>

**`subscribeReadMarks`** · `src/frontend/lib/client/state/sessionRows.ts:169-178` · function · ×1 files · ×1 uses

```ts
export function subscribeReadMarks(listener: () => void): () => void
```

Call `listener` whenever the read marks change, here or in another app instance. Returns the unsubscribe.

<a id="interface-threadOfSession"></a>

**`threadOfSession`** · `src/frontend/lib/client/state/sessionRows.ts:258-262` · function · ×1 files · ×2 uses

```ts
export async function threadOfSession(sessionId: string): Promise<ThreadSummary | null>
```

The listed thread of Pi session `sessionId`: the thread with that id or imported from that file. Null when none is listed
(a factory agent's session, contract legacy-session-transcript).

<a id="interface-watchSessionRows"></a>

**`watchSessionRows`** · `src/frontend/lib/client/state/sessionRows.ts:225-234` · function · ×1 files · ×1 uses

```ts
export function watchSessionRows(): () => void
```

Keep every session row list live while anything watches; returns the stop.

<a id="interface-PROMPT_CACHE_LIFETIME_MS"></a>

**`PROMPT_CACHE_LIFETIME_MS`** · `src/frontend/lib/client/state/sessionRows.ts:21` · constant · ×0 files · ×0 uses

```ts
export const PROMPT_CACHE_LIFETIME_MS
```

How long a provider likely keeps a prompt cached after a thread's last change: the shortest common lifetime (Anthropic's 5 min).

<a id="interface-UNTITLED_SESSION"></a>

**`UNTITLED_SESSION`** · `src/frontend/lib/client/state/sessionRows.ts:19` · constant · ×0 files · ×0 uses

```ts
export const UNTITLED_SESSION
```

Shown for a row whose thread names no title.

<a id="interface-importedSessionId"></a>

**`importedSessionId`** · `src/frontend/lib/client/state/sessionRows.ts:54-59` · function · ×0 files · ×0 uses

```ts
export function importedSessionId(thread: Pick<ThreadSummary, "imported">): string | null
```

The Pi session id of an imported thread's original file (`<time>_<id>.jsonl`, Pi and OMP alike), null when not imported.

<a id="interface-isUnread"></a>

**`isUnread`** · `src/frontend/lib/client/state/sessionRows.ts:92-95` · function · ×0 files · ×0 uses

```ts
export function isUnread(thread: Pick<ThreadSummary, "status" | "updatedAt">, readMark: string | undefined): boolean
```

Whether `thread` changed since the `updatedAt` the user last read (`readMark`); never while it runs or before a baseline.

<a id="interface-sessionRows"></a>

**`sessionRows`** · `src/frontend/lib/client/state/sessionRows.ts:73-75` · function · ×0 files · ×0 uses

```ts
export function sessionRows(threads: readonly ThreadSummary[]): SessionRow[]
```

The rows of `threads`, newest first.
