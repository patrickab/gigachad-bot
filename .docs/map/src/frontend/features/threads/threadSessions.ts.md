# `src/frontend/features/threads/threadSessions.ts`

React bindings of the Pi session lists (`@/lib/client`'s `state/sessionRows.ts`): the rows of a filter, kept live while…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/components/ui/StatusDot.tsx`](../../components/ui/StatusDot.tsx.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/mobile/sessions/SessionList.tsx`](../mobile/sessions/SessionList.tsx.md)
- [`src/frontend/features/navigation/TabPicker.tsx`](../navigation/TabPicker.tsx.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](../pi/PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/PiWorkspacePicker.tsx`](../pi/PiWorkspacePicker.tsx.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](../pi/SessionInbox.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../pi/usePiSidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useSessionRows`](#interface-useSessionRows) | function | ×6 | ×6 | The rows of `filter`, newest first, kept live. | `src/frontend/features/threads/threadSessions.ts:19-23` |
| [`useSessionStatuses`](#interface-useSessionStatuses) | function | ×4 | ×4 | The dot of every row in `rows`, keyed by row key. | `src/frontend/features/threads/threadSessions.ts:79-82` |
| [`sessionStatusMark`](#interface-sessionStatusMark) | function | ×2 | ×2 | The dot of a session's state at `now`, null while idle, read and cold. | `src/frontend/features/threads/threadSessions.ts:48-55` |
| [`SessionStatusMark`](#interface-SessionStatusMark) | interface | ×1 | ×1 | A session's dot: its tone, whether only its ring shows, and its accessible name. | `src/frontend/features/threads/threadSessions.ts:34-38` |
| [`sessionGroupMark`](#interface-sessionGroupMark) | function | ×1 | ×1 | The most pressing mark of `statuses` at `now`, null when none has one. | `src/frontend/features/threads/threadSessions.ts:61-64` |
| [`useNowUntil`](#interface-useNowUntil) | function | ×1 | ×2 | The current time, moved on when the earliest of `untils` still ahead passes, so a warm cache turns cold on screen. | `src/frontend/features/threads/threadSessions.ts:67-76` |
| [`useThreadSessionStatus`](#interface-useThreadSessionStatus) | function | ×1 | ×1 | The dot of thread `threadId` from the list of every session, idle and read for null or a thread not listed. | `src/frontend/features/threads/threadSessions.ts:26-31` |

<a id="interface-useSessionRows"></a>

**`useSessionRows`** · `src/frontend/features/threads/threadSessions.ts:19-23` · function · ×6 files · ×6 uses

```ts
export function useSessionRows(filter: ThreadListFilter = {}): { rows: SessionRow[]; loading: boolean; error: string | null; retry: () => void }
```

The rows of `filter`, newest first, kept live.

<a id="interface-useSessionStatuses"></a>

**`useSessionStatuses`** · `src/frontend/features/threads/threadSessions.ts:79-82` · function · ×4 files · ×4 uses

```ts
export function useSessionStatuses(rows: readonly SessionRow[]): ReadonlyMap<string, SessionStatus>
```

The dot of every row in `rows`, keyed by row key.

<a id="interface-sessionStatusMark"></a>

**`sessionStatusMark`** · `src/frontend/features/threads/threadSessions.ts:48-55` · function · ×2 files · ×2 uses

```ts
export function sessionStatusMark(status: MarkedStatus, now = Date.now()): SessionStatusMark | null
```

The dot of a session's state at `now`, null while idle, read and cold.

- Waiting, running (pulsing) and failed win
- Otherwise filled means unread, hollow read; green means ready: the prompt cache is warm, so going on is cheap

<a id="interface-SessionStatusMark"></a>

**`SessionStatusMark`** · `src/frontend/features/threads/threadSessions.ts:34-38` · interface · ×1 files · ×1 uses

```ts
export interface SessionStatusMark
```

A session's dot: its tone, whether only its ring shows, and its accessible name.

<a id="interface-sessionGroupMark"></a>

**`sessionGroupMark`** · `src/frontend/features/threads/threadSessions.ts:61-64` · function · ×1 files · ×1 uses

```ts
export function sessionGroupMark(statuses: readonly MarkedStatus[], now = Date.now()): SessionStatusMark | null
```

The most pressing mark of `statuses` at `now`, null when none has one.

<a id="interface-useNowUntil"></a>

**`useNowUntil`** · `src/frontend/features/threads/threadSessions.ts:67-76` · function · ×1 files · ×2 uses

```ts
export function useNowUntil(untils: readonly (number | undefined)[]): number
```

The current time, moved on when the earliest of `untils` still ahead passes, so a warm cache turns cold on screen.

<a id="interface-useThreadSessionStatus"></a>

**`useThreadSessionStatus`** · `src/frontend/features/threads/threadSessions.ts:26-31` · function · ×1 files · ×1 uses

```ts
export function useThreadSessionStatus(threadId: string | null): SessionStatus
```

The dot of thread `threadId` from the list of every session, idle and read for null or a thread not listed.
