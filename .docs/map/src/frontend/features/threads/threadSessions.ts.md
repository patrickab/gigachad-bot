# `src/frontend/features/threads/threadSessions.ts`

Gives components the live session list, each session's status dot and the match of a search by title and folder.

Shared by the desktop's lists and the phone's sessions list, so both show the same dot for a session and find it by the same words. The dot tells whether a session waits for the user, is being reviewed or merged, runs, failed or has unread output, and whether its prompt cache is still warm.

Consumes:
- The data layer's shared session rows, with each thread's read time
- The data layer's list of threads whose subagents still work

Provides:
- One mark per session, the factory work of its waves included, and for a group the most pressing one
- A clock that moves on when the next warm cache expires
- A query names a session when every word stands in its title or full folder path, ignoring case

Invariants:
- The order in which the marks are declared is their priority for a group, so a new mark goes in at its rank; a warm cache alone never marks a group

Facts:
- Waves the session started count like its own work but hide none of its failures, and working subagents hide none either
- Each mount of the list hook reads the list from the backend again, while the held rows show meanwhile
- The poll of which threads have subagents (one timer for all lists, every 10 s) re-reads instead of joining the read under way, so a request hanging on a dead connection gets replaced
- The status map of all rows is rebuilt on every render of its user

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/components/ui/SessionDot.tsx`](../../components/ui/SessionDot.tsx.md)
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
- [`src/frontend/features/pi/OtherSessions.tsx`](../pi/OtherSessions.tsx.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](../pi/PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/PiWorkspacePicker.tsx`](../pi/PiWorkspacePicker.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../pi/usePiSidebar.tsx.md)
- [`src/frontend/features/schedules/TaskForm.tsx`](../schedules/TaskForm.tsx.md)
- [`src/frontend/features/threads/inboxGroups.ts`](inboxGroups.ts.md)
- [`src/frontend/features/threads/sessionStandings.ts`](sessionStandings.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useSessionRows`](#interface-useSessionRows) | function | ×11 | ×13 | The rows of every session, newest first, kept live. | `src/frontend/features/threads/threadSessions.ts:14-18` |
| [`sessionStatusMark`](#interface-sessionStatusMark) | function | ×5 | ×5 | The dot of a session at `now`, null while idle, read and cold. | `src/frontend/features/threads/threadSessions.ts:59-80` |
| [`isSessionNamed`](#interface-isSessionNamed) | function | ×3 | ×3 | Whether every word of `query` stands in the title or folder of `row`, ignoring case. | `src/frontend/features/threads/threadSessions.ts:21-24` |
| [`SessionStatusMark`](#interface-SessionStatusMark) | interface | ×1 | ×1 | A session's dot: `state` decides its look, `label` says what exactly goes on. | `src/frontend/features/threads/threadSessions.ts:27-30` |
| [`sessionGroupMark`](#interface-sessionGroupMark) | function | ×1 | ×1 | The most pressing mark of `statuses`, null when none has one. What is done and read needs no sign on a group. | `src/frontend/features/threads/threadSessions.ts:83-86` |
| [`useNowUntil`](#interface-useNowUntil) | function | ×1 | ×1 | The current time in ms, updated when the earliest of `untils` still ahead passes. | `src/frontend/features/threads/threadSessions.ts:94-103` |
| [`useSessionStatuses`](#interface-useSessionStatuses) | function | ×1 | ×1 | The status of every row by its key, kept current while the page is visible. | `src/frontend/features/threads/threadSessions.ts:110-114` |

<a id="interface-useSessionRows"></a>

**`useSessionRows`** · `src/frontend/features/threads/threadSessions.ts:14-18` · function · ×11 files · ×13 uses

```ts
export function useSessionRows(): { rows: SessionRow[]; loading: boolean; error: string | null; retry: () => void }
```

The rows of every session, newest first, kept live.

<a id="interface-sessionStatusMark"></a>

**`sessionStatusMark`** · `src/frontend/features/threads/threadSessions.ts:59-80` · function · ×5 files · ×5 uses

```ts
export function sessionStatusMark(status: MarkedStatus, now = Date.now()): SessionStatusMark | null
```

The dot of a session at `now`, null while idle, read and cold.

- Waves the session started count like its own work, but hide no failure of the session
- Subagents still at work hide no failure either
- A warm prompt cache makes going on cheap

<a id="interface-isSessionNamed"></a>

**`isSessionNamed`** · `src/frontend/features/threads/threadSessions.ts:21-24` · function · ×3 files · ×3 uses

```ts
export function isSessionNamed(row: SessionRow, query: string): boolean
```

Whether every word of `query` stands in the title or folder of `row`, ignoring case.

<a id="interface-SessionStatusMark"></a>

**`SessionStatusMark`** · `src/frontend/features/threads/threadSessions.ts:27-30` · interface · ×1 files · ×1 uses

```ts
export interface SessionStatusMark
```

A session's dot: `state` decides its look, `label` says what exactly goes on.

<a id="interface-sessionGroupMark"></a>

**`sessionGroupMark`** · `src/frontend/features/threads/threadSessions.ts:83-86` · function · ×1 files · ×1 uses

```ts
export function sessionGroupMark(statuses: readonly MarkedStatus[]): SessionStatusMark | null
```

The most pressing mark of `statuses`, null when none has one. What is done and read needs no sign on a group.

<a id="interface-useNowUntil"></a>

**`useNowUntil`** · `src/frontend/features/threads/threadSessions.ts:94-103` · function · ×1 files · ×1 uses

```ts
export function useNowUntil(untils: readonly (number | undefined)[]): number
```

The current time in ms, updated when the earliest of `untils` still ahead passes.

<a id="interface-useSessionStatuses"></a>

**`useSessionStatuses`** · `src/frontend/features/threads/threadSessions.ts:110-114` · function · ×1 files · ×1 uses

```ts
export function useSessionStatuses(rows: readonly SessionRow[]): ReadonlyMap<string, SessionStatus>
```

The status of every row by its key, kept current while the page is visible.
