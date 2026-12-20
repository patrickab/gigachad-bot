# `src/frontend/features/threads/threadSessions.ts`

The rows of the Pi session lists (sidebar, session picker, workspace picker, tab dots, notifications): the user's…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/features/threads/threadSocket.ts`](threadSocket.ts.md)
- [`src/frontend/features/threads/transcript.ts`](transcript.ts.md)
- [`src/frontend/features/threads/types.ts`](types.ts.md)
- [`src/frontend/features/threads/useResource.ts`](useResource.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/resource.ts`](../../lib/resource.ts.md)
- [`src/frontend/lib/storage.ts`](../../lib/storage.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/features/pi/LegacySessionTab.tsx`](../pi/LegacySessionTab.tsx.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](../pi/PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/PiWorkspacePicker.tsx`](../pi/PiWorkspacePicker.tsx.md)
- [`src/frontend/features/pi/notifications.ts`](../pi/notifications.ts.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../pi/usePiSidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionRow`](#interface-SessionRow) | type | ×3 | ×23 | One row of a session list: a thread, or an interactive session file that opens by importing it. | `src/frontend/features/threads/threadSessions.ts:44-46` |
| [`threadOfRow`](#interface-threadOfRow) | function | ×3 | ×3 | The thread of `row`: a thread row's own, an importable file imported now (registered to the user). | `src/frontend/features/threads/threadSessions.ts:295-300` |
| [`useSessionRows`](#interface-useSessionRows) | function | ×3 | ×3 | The merged rows of `filter`, newest first, kept live. | `src/frontend/features/threads/threadSessions.ts:256-260` |
| [`SessionStatus`](#interface-SessionStatus) | interface | ×2 | ×6 | What a row's dot shows. | `src/frontend/features/threads/threadSessions.ts:54-61` |
| [`markThreadRead`](#interface-markThreadRead) | function | ×2 | ×2 | Clear the unread mark of `threadId`, e.g. while it is in view. | `src/frontend/features/threads/threadSessions.ts:165-169` |
| [`useSessionStatuses`](#interface-useSessionStatuses) | function | ×2 | ×2 | The dot of every row in `rows`, keyed by row key. | `src/frontend/features/threads/threadSessions.ts:271-274` |
| [`SessionNode`](#interface-SessionNode) | interface | ×1 | ×1 |  | `src/frontend/features/threads/threadSessions.ts:48-51` |
| [`archiveSessionRow`](#interface-archiveSessionRow) | function | ×1 | ×1 |  | `src/frontend/features/threads/threadSessions.ts:327-332` |
| [`deleteSessionRow`](#interface-deleteSessionRow) | function | ×1 | ×1 | Delete `row`'s thread; an importable file is imported first, so it leaves the lists while the file stays on disk. | `src/frontend/features/threads/threadSessions.ts:335-340` |
| [`observeSessionThreads`](#interface-observeSessionThreads) | function | ×1 | ×1 | Call `listener` with every thread of the list of every session each time it is read; keeps the list live. Returns the… | `src/frontend/features/threads/threadSessions.ts:277-290` |
| [`pinSessionRow`](#interface-pinSessionRow) | function | ×1 | ×1 |  | `src/frontend/features/threads/threadSessions.ts:321-325` |
| [`readSessionTranscript`](#interface-readSessionTranscript) | function | ×1 | ×1 | The whole transcript of `row`: a thread's (an imported one's history before it), or a file's read-only. | `src/frontend/features/threads/threadSessions.ts:343-354` |
| [`searchSessionThreads`](#interface-searchSessionThreads) | function | ×1 | ×1 | Threads whose transcripts match `query`, none for a blank query. | `src/frontend/features/threads/threadSessions.ts:357-360` |
| [`sessionForest`](#interface-sessionForest) | function | ×1 | ×1 | Forks nested under the thread they branched from, newest first; a fork whose parent is not in `rows` is a root. | `src/frontend/features/threads/threadSessions.ts:97-108` |
| [`threadOfSession`](#interface-threadOfSession) | function | ×1 | ×2 | The thread of Pi session `sessionId`: a listed thread with that id or imported from that file, else the interactive… | `src/frontend/features/threads/threadSessions.ts:306-319` |
| [`useThreadSessionStatus`](#interface-useThreadSessionStatus) | function | ×1 | ×2 | The dot of thread `threadId` from the list of every session, idle and read for null or a thread not listed. | `src/frontend/features/threads/threadSessions.ts:263-268` |
| [`ImportableSession`](../../lib/domain/threads.ts.md#interface-ImportableSession) | re-export | ×0 | ×0 | from src/frontend/lib/domain/threads.ts | `src/frontend/features/threads/threadSessions.ts:23` |
| [`PROMPT_CACHE_LIFETIME_MS`](#interface-PROMPT_CACHE_LIFETIME_MS) | constant | ×0 | ×0 | How long a provider likely keeps a prompt cached after a thread's last change: the shortest common lifetime… | `src/frontend/features/threads/threadSessions.ts:28` |
| [`UNTITLED_SESSION`](#interface-UNTITLED_SESSION) | constant | ×0 | ×0 | Shown for a row whose thread or file names no title. | `src/frontend/features/threads/threadSessions.ts:26` |
| [`importedSessionId`](#interface-importedSessionId) | function | ×0 | ×0 | The Pi session id of an imported thread's original file (`&lt;time>_&lt;id>.jsonl`, Pi and OMP alike), null when not imported. | `src/frontend/features/threads/threadSessions.ts:66-71` |
| [`isUnread`](#interface-isUnread) | function | ×0 | ×0 | Whether `thread` changed since the `updatedAt` the user last read (`readMark`); never while it runs or before a… | `src/frontend/features/threads/threadSessions.ts:111-114` |
| [`sessionRows`](#interface-sessionRows) | function | ×0 | ×0 | Threads and importable files as one list, newest first; a file an imported thread already holds is left out. | `src/frontend/features/threads/threadSessions.ts:90-94` |
| [`sessionStatus`](#interface-sessionStatus) | function | ×0 | ×0 | The dot of `row`, given its read mark. An idle row's cache is warm for `PROMPT_CACHE_LIFETIME_MS` after its last change. | `src/frontend/features/threads/threadSessions.ts:117-129` |

<a id="interface-SessionRow"></a>

**`SessionRow`** · `src/frontend/features/threads/threadSessions.ts:44-46` · type · ×3 files · ×23 uses

```ts
export type SessionRow
```

One row of a session list: a thread, or an interactive session file that opens by importing it.

<a id="interface-threadOfRow"></a>

**`threadOfRow`** · `src/frontend/features/threads/threadSessions.ts:295-300` · function · ×3 files · ×3 uses

```ts
export async function threadOfRow(row: SessionRow): Promise<ThreadSummary>
```

The thread of `row`: a thread row's own, an importable file imported now (registered to the user).

<a id="interface-useSessionRows"></a>

**`useSessionRows`** · `src/frontend/features/threads/threadSessions.ts:256-260` · function · ×3 files · ×3 uses

```ts
export function useSessionRows(filter: ThreadListFilter = {}): { rows: SessionRow[]; loading: boolean; error: string | null }
```

The merged rows of `filter`, newest first, kept live.

<a id="interface-SessionStatus"></a>

**`SessionStatus`** · `src/frontend/features/threads/threadSessions.ts:54-61` · interface · ×2 files · ×6 uses

```ts
export interface SessionStatus
```

What a row's dot shows.

<a id="interface-markThreadRead"></a>

**`markThreadRead`** · `src/frontend/features/threads/threadSessions.ts:165-169` · function · ×2 files · ×2 uses

```ts
export function markThreadRead(threadId: string): void
```

Clear the unread mark of `threadId`, e.g. while it is in view.

<a id="interface-useSessionStatuses"></a>

**`useSessionStatuses`** · `src/frontend/features/threads/threadSessions.ts:271-274` · function · ×2 files · ×2 uses

```ts
export function useSessionStatuses(rows: readonly SessionRow[]): ReadonlyMap<string, SessionStatus>
```

The dot of every row in `rows`, keyed by row key.

<a id="interface-SessionNode"></a>

**`SessionNode`** · `src/frontend/features/threads/threadSessions.ts:48-51` · interface · ×1 files · ×1 uses

```ts
export interface SessionNode
```

<a id="interface-archiveSessionRow"></a>

**`archiveSessionRow`** · `src/frontend/features/threads/threadSessions.ts:327-332` · function · ×1 files · ×1 uses

```ts
export async function archiveSessionRow(row: SessionRow, archived: boolean): Promise<ThreadSummary>
```

<a id="interface-deleteSessionRow"></a>

**`deleteSessionRow`** · `src/frontend/features/threads/threadSessions.ts:335-340` · function · ×1 files · ×1 uses

```ts
export async function deleteSessionRow(row: SessionRow): Promise<ThreadSummary>
```

Delete `row`'s thread; an importable file is imported first, so it leaves the lists while the file stays on disk.

<a id="interface-observeSessionThreads"></a>

**`observeSessionThreads`** · `src/frontend/features/threads/threadSessions.ts:277-290` · function · ×1 files · ×1 uses

```ts
export function observeSessionThreads(listener: (threads: ThreadSummary[]) => void): () => void
```

Call `listener` with every thread of the list of every session each time it is read; keeps the list live. Returns the stop.

<a id="interface-pinSessionRow"></a>

**`pinSessionRow`** · `src/frontend/features/threads/threadSessions.ts:321-325` · function · ×1 files · ×1 uses

```ts
export async function pinSessionRow(row: SessionRow, pinned: boolean): Promise<void>
```

<a id="interface-readSessionTranscript"></a>

**`readSessionTranscript`** · `src/frontend/features/threads/threadSessions.ts:343-354` · function · ×1 files · ×1 uses

```ts
export async function readSessionTranscript(row: SessionRow): Promise<Transcript>
```

The whole transcript of `row`: a thread's (an imported one's history before it), or a file's read-only.

<a id="interface-searchSessionThreads"></a>

**`searchSessionThreads`** · `src/frontend/features/threads/threadSessions.ts:357-360` · function · ×1 files · ×1 uses

```ts
export async function searchSessionThreads(query: string, signal?: AbortSignal): Promise<ThreadSearchResult[]>
```

Threads whose transcripts match `query`, none for a blank query.

<a id="interface-sessionForest"></a>

**`sessionForest`** · `src/frontend/features/threads/threadSessions.ts:97-108` · function · ×1 files · ×1 uses

```ts
export function sessionForest(rows: readonly SessionRow[]): SessionNode[]
```

Forks nested under the thread they branched from, newest first; a fork whose parent is not in `rows` is a root.

<a id="interface-threadOfSession"></a>

**`threadOfSession`** · `src/frontend/features/threads/threadSessions.ts:306-319` · function · ×1 files · ×2 uses

```ts
export async function threadOfSession(sessionId: string): Promise<ThreadSummary | null>
```

The thread of Pi session `sessionId`: a listed thread with that id or imported from that file, else the interactive file
imported now. Null when no interactive file has the id (a factory agent's session, contract legacy-session-transcript).

<a id="interface-useThreadSessionStatus"></a>

**`useThreadSessionStatus`** · `src/frontend/features/threads/threadSessions.ts:263-268` · function · ×1 files · ×2 uses

```ts
export function useThreadSessionStatus(threadId: string | null): SessionStatus
```

The dot of thread `threadId` from the list of every session, idle and read for null or a thread not listed.

<a id="interface-ImportableSession"></a>

**`ImportableSession`** · `src/frontend/features/threads/threadSessions.ts:23` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md#interface-ImportableSession)

<a id="interface-PROMPT_CACHE_LIFETIME_MS"></a>

**`PROMPT_CACHE_LIFETIME_MS`** · `src/frontend/features/threads/threadSessions.ts:28` · constant · ×0 files · ×0 uses

```ts
export const PROMPT_CACHE_LIFETIME_MS
```

How long a provider likely keeps a prompt cached after a thread's last change: the shortest common lifetime (Anthropic's 5 min).

<a id="interface-UNTITLED_SESSION"></a>

**`UNTITLED_SESSION`** · `src/frontend/features/threads/threadSessions.ts:26` · constant · ×0 files · ×0 uses

```ts
export const UNTITLED_SESSION
```

Shown for a row whose thread or file names no title.

<a id="interface-importedSessionId"></a>

**`importedSessionId`** · `src/frontend/features/threads/threadSessions.ts:66-71` · function · ×0 files · ×0 uses

```ts
export function importedSessionId(thread: Pick<ThreadSummary, "imported">): string | null
```

The Pi session id of an imported thread's original file (`<time>_<id>.jsonl`, Pi and OMP alike), null when not imported.

<a id="interface-isUnread"></a>

**`isUnread`** · `src/frontend/features/threads/threadSessions.ts:111-114` · function · ×0 files · ×0 uses

```ts
export function isUnread(thread: Pick<ThreadSummary, "status" | "updatedAt">, readMark: string | undefined): boolean
```

Whether `thread` changed since the `updatedAt` the user last read (`readMark`); never while it runs or before a baseline.

<a id="interface-sessionRows"></a>

**`sessionRows`** · `src/frontend/features/threads/threadSessions.ts:90-94` · function · ×0 files · ×0 uses

```ts
export function sessionRows(threads: readonly ThreadSummary[], importables: readonly ImportableSession[]): SessionRow[]
```

Threads and importable files as one list, newest first; a file an imported thread already holds is left out.

<a id="interface-sessionStatus"></a>

**`sessionStatus`** · `src/frontend/features/threads/threadSessions.ts:117-129` · function · ×0 files · ×0 uses

```ts
export function sessionStatus(row: SessionRow, readMark: string | undefined): SessionStatus
```

The dot of `row`, given its read mark. An idle row's cache is warm for `PROMPT_CACHE_LIFETIME_MS` after its last change.
