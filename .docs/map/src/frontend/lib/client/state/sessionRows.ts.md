# `src/frontend/lib/client/state/sessionRows.ts`

Builds the merged rows (threads plus importable files) of every Pi session list, with read marks and list resources.

Rows carry the thread's own `cwd`, copied verbatim from the summary; nothing here resolves a worktree to a repository. Grouping by checkout happens later in `features/pi/usePiSidebar`.

Consumes:
- fetchThreads and fetchImportableSessions (`GET /api/threads`, `/api/threads/importable`) with an optional `{cwd, archived}` filter
- threadSocket `threads_changed` and resync frames
- platform storage for read marks (`thread-read-marks`)

Provides:
- sessionRows, sessionForest (forks nested under their parent), sessionStatus, isUnread
- sessionRowList(filter), watchSessionRows, observeSessionThreads
- threadOfRow, threadOfSession, pin/archive/deleteSessionRow, readSessionTranscript, searchSessionThreads

Invariants:
- A row's `cwd` is `thread.cwd` or the importable file's cwd, unchanged
- An importable row whose session id an imported thread carries is dropped
- Every list is keyed by the filter's JSON (`cwd`, `archived`) and re-read on `threads_changed`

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
- [`src/frontend/lib/domain/threads.ts`](../../domain/threads.ts.md)

## Imported by

- [`src/frontend/lib/client/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionRow`](#interface-SessionRow) | type | ×6 | ×36 | One row of a session list: a thread, or an interactive session file that opens by importing it. | `src/frontend/lib/client/state/sessionRows.ts:41-43` |
| [`SessionStatus`](#interface-SessionStatus) | interface | ×4 | ×10 | What a row's dot shows. | `src/frontend/lib/client/state/sessionRows.ts:51-58` |
| [`threadOfRow`](#interface-threadOfRow) | function | ×4 | ×4 | The thread of `row`: a thread row's own, an importable file imported now (registered to the user). | `src/frontend/lib/client/state/sessionRows.ts:272-277` |
| [`deleteSessionRow`](#interface-deleteSessionRow) | function | ×2 | ×2 | Delete `row`'s thread; an importable file is imported first, so it leaves the lists while the file stays on disk. | `src/frontend/lib/client/state/sessionRows.ts:312-317` |
| [`markThreadRead`](#interface-markThreadRead) | function | ×2 | ×2 | Clear the unread mark of `threadId`, e.g. while it is in view. | `src/frontend/lib/client/state/sessionRows.ts:171-176` |
| [`IDLE_SESSION_STATUS`](#interface-IDLE_SESSION_STATUS) | constant | ×1 | ×1 |  | `src/frontend/lib/client/state/sessionRows.ts:60` |
| [`SessionNode`](#interface-SessionNode) | interface | ×1 | ×1 |  | `src/frontend/lib/client/state/sessionRows.ts:45-48` |
| [`archiveSessionRow`](#interface-archiveSessionRow) | function | ×1 | ×2 |  | `src/frontend/lib/client/state/sessionRows.ts:304-309` |
| [`currentReadMarks`](#interface-currentReadMarks) | function | ×1 | ×2 | Per thread id the `updatedAt` the user last read; the same object until the marks change. | `src/frontend/lib/client/state/sessionRows.ts:148-151` |
| [`observeSessionThreads`](#interface-observeSessionThreads) | function | ×1 | ×1 | Call `listener` with every thread of the list of every session each time it is read; keeps the list live. Returns the… | `src/frontend/lib/client/state/sessionRows.ts:254-267` |
| [`pinSessionRow`](#interface-pinSessionRow) | function | ×1 | ×1 |  | `src/frontend/lib/client/state/sessionRows.ts:298-302` |
| [`readSessionTranscript`](#interface-readSessionTranscript) | function | ×1 | ×1 | The whole transcript of `row`: a thread's (an imported one's history before it), or a file's read-only. | `src/frontend/lib/client/state/sessionRows.ts:320-331` |
| [`searchSessionThreads`](#interface-searchSessionThreads) | function | ×1 | ×1 | Threads whose transcripts match `query`, none for a blank query. | `src/frontend/lib/client/state/sessionRows.ts:334-337` |
| [`sessionForest`](#interface-sessionForest) | function | ×1 | ×1 | Forks nested under the thread they branched from, newest first; a fork whose parent is not in `rows` is a root. | `src/frontend/lib/client/state/sessionRows.ts:94-105` |
| [`sessionRowList`](#interface-sessionRowList) | function | ×1 | ×1 | The merged rows of `filter`, newest first. | `src/frontend/lib/client/state/sessionRows.ts:215-223` |
| [`sessionStatus`](#interface-sessionStatus) | function | ×1 | ×2 | The dot of `row`, given its read mark. An idle row's cache is warm for `PROMPT_CACHE_LIFETIME_MS` after its last change. | `src/frontend/lib/client/state/sessionRows.ts:114-126` |
| [`subscribeReadMarks`](#interface-subscribeReadMarks) | function | ×1 | ×1 | Call `listener` whenever the read marks change, here or in another app instance. Returns the unsubscribe. | `src/frontend/lib/client/state/sessionRows.ts:186-195` |
| [`threadOfSession`](#interface-threadOfSession) | function | ×1 | ×2 | The thread of Pi session `sessionId`: a listed thread with that id or imported from that file, else the interactive… | `src/frontend/lib/client/state/sessionRows.ts:283-296` |
| [`watchSessionRows`](#interface-watchSessionRows) | function | ×1 | ×1 | Keep every session row list live while anything watches; returns the stop. | `src/frontend/lib/client/state/sessionRows.ts:242-251` |
| [`PROMPT_CACHE_LIFETIME_MS`](#interface-PROMPT_CACHE_LIFETIME_MS) | constant | ×0 | ×0 | How long a provider likely keeps a prompt cached after a thread's last change: the shortest common lifetime… | `src/frontend/lib/client/state/sessionRows.ts:26` |
| [`UNTITLED_SESSION`](#interface-UNTITLED_SESSION) | constant | ×0 | ×0 | Shown for a row whose thread or file names no title. | `src/frontend/lib/client/state/sessionRows.ts:24` |
| [`importedSessionId`](#interface-importedSessionId) | function | ×0 | ×0 | The Pi session id of an imported thread's original file (`&lt;time>_&lt;id>.jsonl`, Pi and OMP alike), null when not imported. | `src/frontend/lib/client/state/sessionRows.ts:63-68` |
| [`isUnread`](#interface-isUnread) | function | ×0 | ×0 | Whether `thread` changed since the `updatedAt` the user last read (`readMark`); never while it runs or before a… | `src/frontend/lib/client/state/sessionRows.ts:108-111` |
| [`sessionRows`](#interface-sessionRows) | function | ×0 | ×0 | Threads and importable files as one list, newest first; a file an imported thread already holds is left out. | `src/frontend/lib/client/state/sessionRows.ts:87-91` |

<a id="interface-SessionRow"></a>

**`SessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:41-43` · type · ×6 files · ×36 uses

```ts
export type SessionRow
```

One row of a session list: a thread, or an interactive session file that opens by importing it.

<a id="interface-SessionStatus"></a>

**`SessionStatus`** · `src/frontend/lib/client/state/sessionRows.ts:51-58` · interface · ×4 files · ×10 uses

```ts
export interface SessionStatus
```

What a row's dot shows.

<a id="interface-threadOfRow"></a>

**`threadOfRow`** · `src/frontend/lib/client/state/sessionRows.ts:272-277` · function · ×4 files · ×4 uses

```ts
export async function threadOfRow(row: SessionRow): Promise<ThreadSummary>
```

The thread of `row`: a thread row's own, an importable file imported now (registered to the user).

<a id="interface-deleteSessionRow"></a>

**`deleteSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:312-317` · function · ×2 files · ×2 uses

```ts
export async function deleteSessionRow(row: SessionRow): Promise<ThreadSummary>
```

Delete `row`'s thread; an importable file is imported first, so it leaves the lists while the file stays on disk.

<a id="interface-markThreadRead"></a>

**`markThreadRead`** · `src/frontend/lib/client/state/sessionRows.ts:171-176` · function · ×2 files · ×2 uses

```ts
export function markThreadRead(threadId: string): void
```

Clear the unread mark of `threadId`, e.g. while it is in view.

<a id="interface-IDLE_SESSION_STATUS"></a>

**`IDLE_SESSION_STATUS`** · `src/frontend/lib/client/state/sessionRows.ts:60` · constant · ×1 files · ×1 uses

```ts
export const IDLE_SESSION_STATUS: SessionStatus
```

<a id="interface-SessionNode"></a>

**`SessionNode`** · `src/frontend/lib/client/state/sessionRows.ts:45-48` · interface · ×1 files · ×1 uses

```ts
export interface SessionNode
```

<a id="interface-archiveSessionRow"></a>

**`archiveSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:304-309` · function · ×1 files · ×2 uses

```ts
export async function archiveSessionRow(row: SessionRow, archived: boolean): Promise<ThreadSummary>
```

<a id="interface-currentReadMarks"></a>

**`currentReadMarks`** · `src/frontend/lib/client/state/sessionRows.ts:148-151` · function · ×1 files · ×2 uses

```ts
export function currentReadMarks(): Record<string, string>
```

Per thread id the `updatedAt` the user last read; the same object until the marks change.

<a id="interface-observeSessionThreads"></a>

**`observeSessionThreads`** · `src/frontend/lib/client/state/sessionRows.ts:254-267` · function · ×1 files · ×1 uses

```ts
export function observeSessionThreads(listener: (threads: ThreadSummary[]) => void): () => void
```

Call `listener` with every thread of the list of every session each time it is read; keeps the list live. Returns the stop.

<a id="interface-pinSessionRow"></a>

**`pinSessionRow`** · `src/frontend/lib/client/state/sessionRows.ts:298-302` · function · ×1 files · ×1 uses

```ts
export async function pinSessionRow(row: SessionRow, pinned: boolean): Promise<void>
```

<a id="interface-readSessionTranscript"></a>

**`readSessionTranscript`** · `src/frontend/lib/client/state/sessionRows.ts:320-331` · function · ×1 files · ×1 uses

```ts
export async function readSessionTranscript(row: SessionRow): Promise<Transcript>
```

The whole transcript of `row`: a thread's (an imported one's history before it), or a file's read-only.

<a id="interface-searchSessionThreads"></a>

**`searchSessionThreads`** · `src/frontend/lib/client/state/sessionRows.ts:334-337` · function · ×1 files · ×1 uses

```ts
export async function searchSessionThreads(query: string, signal?: AbortSignal): Promise<ThreadSearchResult[]>
```

Threads whose transcripts match `query`, none for a blank query.

<a id="interface-sessionForest"></a>

**`sessionForest`** · `src/frontend/lib/client/state/sessionRows.ts:94-105` · function · ×1 files · ×1 uses

```ts
export function sessionForest(rows: readonly SessionRow[]): SessionNode[]
```

Forks nested under the thread they branched from, newest first; a fork whose parent is not in `rows` is a root.

<a id="interface-sessionRowList"></a>

**`sessionRowList`** · `src/frontend/lib/client/state/sessionRows.ts:215-223` · function · ×1 files · ×1 uses

```ts
export function sessionRowList(filter: ThreadListFilter = {}): Resource<SessionRow[]>
```

The merged rows of `filter`, newest first.

<a id="interface-sessionStatus"></a>

**`sessionStatus`** · `src/frontend/lib/client/state/sessionRows.ts:114-126` · function · ×1 files · ×2 uses

```ts
export function sessionStatus(row: SessionRow, readMark: string | undefined): SessionStatus
```

The dot of `row`, given its read mark. An idle row's cache is warm for `PROMPT_CACHE_LIFETIME_MS` after its last change.

<a id="interface-subscribeReadMarks"></a>

**`subscribeReadMarks`** · `src/frontend/lib/client/state/sessionRows.ts:186-195` · function · ×1 files · ×1 uses

```ts
export function subscribeReadMarks(listener: () => void): () => void
```

Call `listener` whenever the read marks change, here or in another app instance. Returns the unsubscribe.

<a id="interface-threadOfSession"></a>

**`threadOfSession`** · `src/frontend/lib/client/state/sessionRows.ts:283-296` · function · ×1 files · ×2 uses

```ts
export async function threadOfSession(sessionId: string): Promise<ThreadSummary | null>
```

The thread of Pi session `sessionId`: a listed thread with that id or imported from that file, else the interactive file
imported now. Null when no interactive file has the id (a factory agent's session, contract legacy-session-transcript).

<a id="interface-watchSessionRows"></a>

**`watchSessionRows`** · `src/frontend/lib/client/state/sessionRows.ts:242-251` · function · ×1 files · ×1 uses

```ts
export function watchSessionRows(): () => void
```

Keep every session row list live while anything watches; returns the stop.

<a id="interface-PROMPT_CACHE_LIFETIME_MS"></a>

**`PROMPT_CACHE_LIFETIME_MS`** · `src/frontend/lib/client/state/sessionRows.ts:26` · constant · ×0 files · ×0 uses

```ts
export const PROMPT_CACHE_LIFETIME_MS
```

How long a provider likely keeps a prompt cached after a thread's last change: the shortest common lifetime (Anthropic's 5 min).

<a id="interface-UNTITLED_SESSION"></a>

**`UNTITLED_SESSION`** · `src/frontend/lib/client/state/sessionRows.ts:24` · constant · ×0 files · ×0 uses

```ts
export const UNTITLED_SESSION
```

Shown for a row whose thread or file names no title.

<a id="interface-importedSessionId"></a>

**`importedSessionId`** · `src/frontend/lib/client/state/sessionRows.ts:63-68` · function · ×0 files · ×0 uses

```ts
export function importedSessionId(thread: Pick<ThreadSummary, "imported">): string | null
```

The Pi session id of an imported thread's original file (`<time>_<id>.jsonl`, Pi and OMP alike), null when not imported.

<a id="interface-isUnread"></a>

**`isUnread`** · `src/frontend/lib/client/state/sessionRows.ts:108-111` · function · ×0 files · ×0 uses

```ts
export function isUnread(thread: Pick<ThreadSummary, "status" | "updatedAt">, readMark: string | undefined): boolean
```

Whether `thread` changed since the `updatedAt` the user last read (`readMark`); never while it runs or before a baseline.

<a id="interface-sessionRows"></a>

**`sessionRows`** · `src/frontend/lib/client/state/sessionRows.ts:87-91` · function · ×0 files · ×0 uses

```ts
export function sessionRows(threads: readonly ThreadSummary[], importables: readonly ImportableSession[]): SessionRow[]
```

Threads and importable files as one list, newest first; a file an imported thread already holds is left out.
