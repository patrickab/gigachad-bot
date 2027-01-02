# `src/frontend/features/threads/sessionStandings.ts`

The whole status of sessions, with the review or merge of their work and the waves they started: what every session…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/features/threads/mergeSteps.ts`](mergeSteps.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](threadSessions.ts.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](threadWorkspace.ts.md)
- [`src/frontend/features/threads/useSupervisedWork.ts`](useSupervisedWork.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/mobile/factory/FactoryHome.tsx`](../mobile/factory/FactoryHome.tsx.md)
- [`src/frontend/features/mobile/sessions/SessionsScreen.tsx`](../mobile/sessions/SessionsScreen.tsx.md)
- [`src/frontend/features/mobile/thread/ThreadScreen.tsx`](../mobile/thread/ThreadScreen.tsx.md)
- [`src/frontend/features/navigation/TabPicker.tsx`](../navigation/TabPicker.tsx.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](../pi/PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](../pi/SessionInbox.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../pi/usePiSidebar.tsx.md)
- [`src/frontend/features/threads/inboxGroups.ts`](inboxGroups.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useWatchedStandings`](#interface-useWatchedStandings) | function | ×3 | ×3 | Like `useSessionStandings`, for a page without the sidebar's inbox: it also keeps the reviews and merges of `rows`… | `src/frontend/features/threads/sessionStandings.ts:44-50` |
| [`useFollowedStandings`](#interface-useFollowedStandings) | function | ×2 | ×2 | Like `useSessionStandings`, for a list beside one that reads the factory: an own read draws it anew at each change of… | `src/frontend/features/threads/sessionStandings.ts:20-27` |
| [`useSessionStandings`](#interface-useSessionStandings) | function | ×2 | ×2 | Tells the status of each of `rows`, kept current. | `src/frontend/features/threads/sessionStandings.ts:30-33` |
| [`hasMergeToFollow`](#interface-hasMergeToFollow) | function | ×1 | ×1 | Whether the session's workspace has a review or merge to follow: only unmerged work has one. A held one counts until… | `src/frontend/features/threads/sessionStandings.ts:39-41` |
| [`heldSessionStanding`](#interface-heldSessionStanding) | function | ×1 | ×1 | Tells the status of a session from what is already held; reads nothing itself. | `src/frontend/features/threads/sessionStandings.ts:53-62` |

<a id="interface-useWatchedStandings"></a>

**`useWatchedStandings`** · `src/frontend/features/threads/sessionStandings.ts:44-50` · function · ×3 files · ×3 uses

```ts
export function useWatchedStandings(rows: readonly SessionRow[]): SessionStandings
```

Like `useSessionStandings`, for a page without the sidebar's inbox: it also keeps the reviews and merges of `rows` current.

<a id="interface-useFollowedStandings"></a>

**`useFollowedStandings`** · `src/frontend/features/threads/sessionStandings.ts:20-27` · function · ×2 files · ×2 uses

```ts
export function useFollowedStandings(rows: readonly SessionRow[]): SessionStandings
```

Like `useSessionStandings`, for a list beside one that reads the factory: an own read draws it anew at each change of tab.

<a id="interface-useSessionStandings"></a>

**`useSessionStandings`** · `src/frontend/features/threads/sessionStandings.ts:30-33` · function · ×2 files · ×2 uses

```ts
export function useSessionStandings(rows: readonly SessionRow[]): SessionStandings
```

Tells the status of each of `rows`, kept current.

<a id="interface-hasMergeToFollow"></a>

**`hasMergeToFollow`** · `src/frontend/features/threads/sessionStandings.ts:39-41` · function · ×1 files · ×1 uses

```ts
export function hasMergeToFollow(status: SessionStatus, isUnmerged: boolean): boolean
```

Whether the session's workspace has a review or merge to follow: only unmerged work has one.
A held one counts until its end is read, because merged work can leave the unmerged threads before that.

<a id="interface-heldSessionStanding"></a>

**`heldSessionStanding`** · `src/frontend/features/threads/sessionStandings.ts:53-62` · function · ×1 files · ×1 uses

```ts
export function heldSessionStanding(): (row: SessionRow) => SessionStatus
```

Tells the status of a session from what is already held; reads nothing itself.
