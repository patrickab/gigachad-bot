# `src/frontend/features/pi/inboxGroups.ts`

Decides which sessions the sidebar inbox lists and in which group each stands.

Consumes:
- Session rows and statuses (the subagents flag among them), held workspaces, unmerged threads, briefings and supervised factory work

Provides:
- The groups Needs you, Running, Pinned and Recent and the reason line of a session that needs the user
- Every session with its full status

Facts:
- Needs you: waiting for an answer, or, when neither running nor under a workspace job, a failed turn, failed merge or open decision
- Factory waves and working subagents count as Running, after an open decision or failure
- Listed when pinned, waiting, unread, under way (subagents included), with a failed merge, open decisions or unmerged work, or updated within the last hour

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/threads/sessionStandings.ts`](../threads/sessionStandings.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../threads/threadSessions.ts.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../threads/threadWorkspace.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/pi/SessionInbox.tsx`](SessionInbox.tsx.md)
- [`src/frontend/features/pi/useHeldArrangement.ts`](useHeldArrangement.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`INBOX_GROUPS`](#interface-INBOX_GROUPS) | constant | ×1 | ×2 |  | `src/frontend/features/pi/inboxGroups.ts:10` |
| [`InboxArrangement`](#interface-InboxArrangement) | type | ×1 | ×3 | The sessions of each group, by key and in order. | `src/frontend/features/pi/inboxGroups.ts:38` |
| [`InboxGroup`](#interface-InboxGroup) | type | ×1 | ×3 |  | `src/frontend/features/pi/inboxGroups.ts:11` |
| [`arrangeInbox`](#interface-arrangeInbox) | function | ×1 | ×2 | Sorts `rows` into the groups, keeping their order within each. | `src/frontend/features/pi/inboxGroups.ts:45-58` |
| [`inboxGroup`](#interface-inboxGroup) | function | ×1 | ×2 | - Reviews, merges, waves and subagents run without the user, so they count as running | `src/frontend/features/pi/inboxGroups.ts:17-23` |
| [`isInboxDue`](#interface-isInboxDue) | function | ×1 | ×2 |  | `src/frontend/features/pi/inboxGroups.ts:31-35` |
| [`needOf`](#interface-needOf) | function | ×1 | ×1 |  | `src/frontend/features/pi/inboxGroups.ts:25-29` |
| [`useInboxSessions`](#interface-useInboxSessions) | function | ×1 | ×1 | Every session with its status, merges and factory work included. | `src/frontend/features/pi/inboxGroups.ts:61-66` |
| [`RECENT_MS`](#interface-RECENT_MS) | constant | ×0 | ×0 | How long after its last activity, or after the user last read it, a session stays in the inbox without another reason… | `src/frontend/features/pi/inboxGroups.ts:8` |

<a id="interface-INBOX_GROUPS"></a>

**`INBOX_GROUPS`** · `src/frontend/features/pi/inboxGroups.ts:10` · constant · ×1 files · ×2 uses

```ts
export const INBOX_GROUPS
```

<a id="interface-InboxArrangement"></a>

**`InboxArrangement`** · `src/frontend/features/pi/inboxGroups.ts:38` · type · ×1 files · ×3 uses

```ts
export type InboxArrangement
```

The sessions of each group, by key and in order.

<a id="interface-InboxGroup"></a>

**`InboxGroup`** · `src/frontend/features/pi/inboxGroups.ts:11` · type · ×1 files · ×3 uses

```ts
export type InboxGroup
```

<a id="interface-arrangeInbox"></a>

**`arrangeInbox`** · `src/frontend/features/pi/inboxGroups.ts:45-58` · function · ×1 files · ×2 uses

```ts
export function arrangeInbox(rows: readonly SessionRow[], groupOf: (row: SessionRow) => InboxGroup, held: InboxArrangement | null = null): InboxArrangement
```

Sorts `rows` into the groups, keeping their order within each.

With `held`, an arrangement the user points at, nothing moves: its rows stay where they are, and new ones follow at the end.

<a id="interface-inboxGroup"></a>

**`inboxGroup`** · `src/frontend/features/pi/inboxGroups.ts:17-23` · function · ×1 files · ×2 uses

```ts
export function inboxGroup(status: SessionStatus, pinned: boolean): InboxGroup
```

- Reviews, merges, waves and subagents run without the user, so they count as running
- Finished work is done until it is read, however old, then recent

<a id="interface-isInboxDue"></a>

**`isInboxDue`** · `src/frontend/features/pi/inboxGroups.ts:31-35` · function · ×1 files · ×2 uses

```ts
export function isInboxDue(row: SessionRow, status: SessionStatus, isUnmerged: boolean, now: number): boolean
```

<a id="interface-needOf"></a>

**`needOf`** · `src/frontend/features/pi/inboxGroups.ts:25-29` · function · ×1 files · ×1 uses

```ts
export function needOf(status: SessionStatus): string | null
```

<a id="interface-useInboxSessions"></a>

**`useInboxSessions`** · `src/frontend/features/pi/inboxGroups.ts:61-66` · function · ×1 files · ×1 uses

```ts
export function useInboxSessions()
```

Every session with its status, merges and factory work included.

<a id="interface-RECENT_MS"></a>

**`RECENT_MS`** · `src/frontend/features/pi/inboxGroups.ts:8` · constant · ×0 files · ×0 uses

```ts
export const RECENT_MS
```

How long after its last activity, or after the user last read it, a session stays in the inbox without another reason to.
