# `src/frontend/features/threads/inboxGroups.ts`

What a session needs from the user, for the sidebar's inbox and the phone's list: its group; for the inbox also the…

## Directory

- [`src/frontend/features/threads/`](../threads.md)

## Imports

- [`src/frontend/features/threads/sessionStandings.ts`](sessionStandings.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](threadSessions.ts.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](threadWorkspace.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/mobile/sessions/SessionsScreen.tsx`](../mobile/sessions/SessionsScreen.tsx.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](../pi/SessionInbox.tsx.md)
- [`src/frontend/features/pi/useHeldArrangement.ts`](../pi/useHeldArrangement.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`inboxGroup`](#interface-inboxGroup) | function | ×2 | ×3 | - Reviews, merges, waves and subagents run without the user, so they count as running | `src/frontend/features/threads/inboxGroups.ts:17-23` |
| [`INBOX_GROUPS`](#interface-INBOX_GROUPS) | constant | ×1 | ×2 |  | `src/frontend/features/threads/inboxGroups.ts:10` |
| [`InboxArrangement`](#interface-InboxArrangement) | type | ×1 | ×3 | The sessions of each group, by key and in order. | `src/frontend/features/threads/inboxGroups.ts:32` |
| [`InboxGroup`](#interface-InboxGroup) | type | ×1 | ×3 |  | `src/frontend/features/threads/inboxGroups.ts:11` |
| [`arrangeInbox`](#interface-arrangeInbox) | function | ×1 | ×2 | Sorts `rows` into the groups, keeping their order within each. | `src/frontend/features/threads/inboxGroups.ts:39-52` |
| [`isInboxDue`](#interface-isInboxDue) | function | ×1 | ×2 |  | `src/frontend/features/threads/inboxGroups.ts:25-29` |
| [`useInboxSessions`](#interface-useInboxSessions) | function | ×1 | ×1 | Every session with its status, merges and factory work included. | `src/frontend/features/threads/inboxGroups.ts:55-60` |
| [`RECENT_MS`](#interface-RECENT_MS) | constant | ×0 | ×0 | How long after its last activity, or after the user last read it, a session stays in the inbox without another reason… | `src/frontend/features/threads/inboxGroups.ts:8` |

<a id="interface-inboxGroup"></a>

**`inboxGroup`** · `src/frontend/features/threads/inboxGroups.ts:17-23` · function · ×2 files · ×3 uses

```ts
export function inboxGroup(status: SessionStatus, pinned: boolean): InboxGroup
```

- Reviews, merges, waves and subagents run without the user, so they count as running
- Finished work is done until it is read, however old, then recent

<a id="interface-INBOX_GROUPS"></a>

**`INBOX_GROUPS`** · `src/frontend/features/threads/inboxGroups.ts:10` · constant · ×1 files · ×2 uses

```ts
export const INBOX_GROUPS
```

<a id="interface-InboxArrangement"></a>

**`InboxArrangement`** · `src/frontend/features/threads/inboxGroups.ts:32` · type · ×1 files · ×3 uses

```ts
export type InboxArrangement
```

The sessions of each group, by key and in order.

<a id="interface-InboxGroup"></a>

**`InboxGroup`** · `src/frontend/features/threads/inboxGroups.ts:11` · type · ×1 files · ×3 uses

```ts
export type InboxGroup
```

<a id="interface-arrangeInbox"></a>

**`arrangeInbox`** · `src/frontend/features/threads/inboxGroups.ts:39-52` · function · ×1 files · ×2 uses

```ts
export function arrangeInbox(rows: readonly SessionRow[], groupOf: (row: SessionRow) => InboxGroup, held: InboxArrangement | null = null): InboxArrangement
```

Sorts `rows` into the groups, keeping their order within each.

With `held`, an arrangement the user points at, nothing moves: its rows stay where they are, and new ones follow at the end.

<a id="interface-isInboxDue"></a>

**`isInboxDue`** · `src/frontend/features/threads/inboxGroups.ts:25-29` · function · ×1 files · ×2 uses

```ts
export function isInboxDue(row: SessionRow, status: SessionStatus, isUnmerged: boolean, now: number): boolean
```

<a id="interface-useInboxSessions"></a>

**`useInboxSessions`** · `src/frontend/features/threads/inboxGroups.ts:55-60` · function · ×1 files · ×1 uses

```ts
export function useInboxSessions()
```

Every session with its status, merges and factory work included.

<a id="interface-RECENT_MS"></a>

**`RECENT_MS`** · `src/frontend/features/threads/inboxGroups.ts:8` · constant · ×0 files · ×0 uses

```ts
export const RECENT_MS
```

How long after its last activity, or after the user last read it, a session stays in the inbox without another reason to.
