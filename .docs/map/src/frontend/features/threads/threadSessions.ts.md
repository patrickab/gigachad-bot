# `src/frontend/features/threads/threadSessions.ts`

Gives components the live session list, each session's status dot and the match of a search by title and folder.

Shared by the desktop's lists and the phone's sessions list, so both show the same dot for a session and find it by the same words. The dot tells whether a session waits for the user, is being merged, runs, failed or has unread output, and whether its prompt cache is still warm.

Consumes:
- The shared client-side session rows
- The user's read marks

Provides:
- One mark per session, the factory work of its waves included, and for a group the most pressing one
- A clock that moves on when the next warm cache expires
- A query names a session when every word stands in its title or full folder path, ignoring case

Invariants:
- Each mark carries its own rank and a group shows the lowest one, so a new mark needs a rank of its own among the others

Facts:
- Each mount of the list hook reads the list from the backend again, while the held rows show meanwhile
- The poll of which threads have subagents re-reads instead of joining the read under way, so a request hanging on a dead connection gets replaced
- A thread missing from the list counts as idle and read
- The status map of all rows is rebuilt on every render of its user

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/hooks/usePolling.ts`](../../hooks/usePolling.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/mobile/factory/FactoryHome.tsx`](../mobile/factory/FactoryHome.tsx.md)
- [`src/frontend/features/mobile/new/NewSession.tsx`](../mobile/new/NewSession.tsx.md)
- [`src/frontend/features/mobile/sessions/SessionsScreen.tsx`](../mobile/sessions/SessionsScreen.tsx.md)
- [`src/frontend/features/mobile/sessions/sessionEntries.ts`](../mobile/sessions/sessionEntries.ts.md)
- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](../mobile/thread/ThreadScreen.tsx.md)
- [`src/frontend/features/navigation/TabPicker.tsx`](../navigation/TabPicker.tsx.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](../pi/PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/PiWorkspacePicker.tsx`](../pi/PiWorkspacePicker.tsx.md)
- [`src/frontend/features/pi/inboxGroups.ts`](../pi/inboxGroups.ts.md)
- [`src/frontend/features/pi/session-page/SessionLog.tsx`](../pi/session-page/SessionLog.tsx.md)
- [`src/frontend/features/pi/session-page/SessionOverview.tsx`](../pi/session-page/SessionOverview.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../pi/usePiSidebar.tsx.md)
- [`src/frontend/features/schedules/TaskForm.tsx`](../schedules/TaskForm.tsx.md)
- [`src/frontend/features/threads/WorkspaceSteps.tsx`](WorkspaceSteps.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useSessionRows`](#interface-useSessionRows) | function | ×12 | ×14 | The rows of every session, newest first, kept live. | `src/frontend/features/threads/threadSessions.ts:18-22` |
| [`useSessionStatuses`](#interface-useSessionStatuses) | function | ×6 | ×6 | The status of every row by its key, kept current while the page is visible. | `src/frontend/features/threads/threadSessions.ts:125-130` |
| [`sessionStatusMark`](#interface-sessionStatusMark) | function | ×5 | ×5 | The dot of a session at `now`, null while idle, read and cold. | `src/frontend/features/threads/threadSessions.ts:76-95` |
| [`useThreadSessionStatus`](#interface-useThreadSessionStatus) | function | ×3 | ×3 | The status of thread `threadId`, idle and read for null or a thread not listed. | `src/frontend/features/threads/threadSessions.ts:25-30` |
| [`isSessionNamed`](#interface-isSessionNamed) | function | ×2 | ×2 | Whether every word of `query` stands in the title or folder of `row`, ignoring case. | `src/frontend/features/threads/threadSessions.ts:33-36` |
| [`SessionStatusMark`](#interface-SessionStatusMark) | interface | ×1 | ×1 | A session's dot. | `src/frontend/features/threads/threadSessions.ts:39-45` |
| [`sessionGroupMark`](#interface-sessionGroupMark) | function | ×1 | ×1 | The most pressing mark of `statuses` at `now`, null when none has one. | `src/frontend/features/threads/threadSessions.ts:98-101` |
| [`useNowUntil`](#interface-useNowUntil) | function | ×1 | ×2 | The current time in ms, updated when the earliest of `untils` still ahead passes. | `src/frontend/features/threads/threadSessions.ts:109-118` |

<a id="interface-useSessionRows"></a>

**`useSessionRows`** · `src/frontend/features/threads/threadSessions.ts:18-22` · function · ×12 files · ×14 uses

```ts
export function useSessionRows(): { rows: SessionRow[]; loading: boolean; error: string | null; retry: () => void }
```

The rows of every session, newest first, kept live.

<a id="interface-useSessionStatuses"></a>

**`useSessionStatuses`** · `src/frontend/features/threads/threadSessions.ts:125-130` · function · ×6 files · ×6 uses

```ts
export function useSessionStatuses(rows: readonly SessionRow[]): ReadonlyMap<string, SessionStatus>
```

The status of every row by its key, kept current while the page is visible.

<a id="interface-sessionStatusMark"></a>

**`sessionStatusMark`** · `src/frontend/features/threads/threadSessions.ts:76-95` · function · ×5 files · ×5 uses

```ts
export function sessionStatusMark(status: MarkedStatus, now = Date.now()): SessionStatusMark | null
```

The dot of a session at `now`, null while idle, read and cold.

- Waves the session started count like its own work, but hide no failure of the session
- Subagents still at work hide no failure either
- Ready: the prompt cache is warm, so going on is cheap

<a id="interface-useThreadSessionStatus"></a>

**`useThreadSessionStatus`** · `src/frontend/features/threads/threadSessions.ts:25-30` · function · ×3 files · ×3 uses

```ts
export function useThreadSessionStatus(threadId: string | null): SessionStatus
```

The status of thread `threadId`, idle and read for null or a thread not listed.

<a id="interface-isSessionNamed"></a>

**`isSessionNamed`** · `src/frontend/features/threads/threadSessions.ts:33-36` · function · ×2 files · ×2 uses

```ts
export function isSessionNamed(row: SessionRow, query: string): boolean
```

Whether every word of `query` stands in the title or folder of `row`, ignoring case.

<a id="interface-SessionStatusMark"></a>

**`SessionStatusMark`** · `src/frontend/features/threads/threadSessions.ts:39-45` · interface · ×1 files · ×1 uses

```ts
export interface SessionStatusMark
```

A session's dot.

<a id="interface-sessionGroupMark"></a>

**`sessionGroupMark`** · `src/frontend/features/threads/threadSessions.ts:98-101` · function · ×1 files · ×1 uses

```ts
export function sessionGroupMark(statuses: readonly MarkedStatus[], now = Date.now()): SessionStatusMark | null
```

The most pressing mark of `statuses` at `now`, null when none has one.

<a id="interface-useNowUntil"></a>

**`useNowUntil`** · `src/frontend/features/threads/threadSessions.ts:109-118` · function · ×1 files · ×2 uses

```ts
export function useNowUntil(untils: readonly (number | undefined)[]): number
```

The current time in ms, updated when the earliest of `untils` still ahead passes.
