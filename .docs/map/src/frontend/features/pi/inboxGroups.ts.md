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

- [`src/frontend/features/threads/mergeSteps.ts`](../threads/mergeSteps.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../threads/threadSessions.ts.md)
- [`src/frontend/features/threads/threadWorkspace.ts`](../threads/threadWorkspace.ts.md)
- [`src/frontend/features/threads/useSupervisedWork.ts`](../threads/useSupervisedWork.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)

## Imported by

- [`src/frontend/features/pi/SessionInbox.tsx`](SessionInbox.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`INBOX_GROUPS`](#interface-INBOX_GROUPS) | constant | ×1 | ×3 |  | `src/frontend/features/pi/inboxGroups.ts:11` |
| [`InboxGroup`](#interface-InboxGroup) | type | ×1 | ×4 |  | `src/frontend/features/pi/inboxGroups.ts:12` |
| [`inboxGroup`](#interface-inboxGroup) | function | ×1 | ×3 | Reviews, merges, waves and subagents run without the user, so they count as running | `src/frontend/features/pi/inboxGroups.ts:15-21` |
| [`isInboxDue`](#interface-isInboxDue) | function | ×1 | ×2 |  | `src/frontend/features/pi/inboxGroups.ts:34-37` |
| [`needOf`](#interface-needOf) | function | ×1 | ×1 |  | `src/frontend/features/pi/inboxGroups.ts:23-28` |
| [`useInboxSessions`](#interface-useInboxSessions) | function | ×1 | ×1 | Every session with its status, merges and factory work included. | `src/frontend/features/pi/inboxGroups.ts:40-50` |
| [`workspaceStanding`](#interface-workspaceStanding) | function | ×1 | ×1 |  | `src/frontend/features/pi/inboxGroups.ts:30-32` |

<a id="interface-INBOX_GROUPS"></a>

**`INBOX_GROUPS`** · `src/frontend/features/pi/inboxGroups.ts:11` · constant · ×1 files · ×3 uses

```ts
export const INBOX_GROUPS
```

<a id="interface-InboxGroup"></a>

**`InboxGroup`** · `src/frontend/features/pi/inboxGroups.ts:12` · type · ×1 files · ×4 uses

```ts
export type InboxGroup
```

<a id="interface-inboxGroup"></a>

**`inboxGroup`** · `src/frontend/features/pi/inboxGroups.ts:15-21` · function · ×1 files · ×3 uses

```ts
export function inboxGroup({ waiting, failed, running, workspaceJob, mergeFailure, openDecisions, factoryWork, hasSubagents }: SessionStatus, pinned: boolean): InboxGroup
```

Reviews, merges, waves and subagents run without the user, so they count as running

<a id="interface-isInboxDue"></a>

**`isInboxDue`** · `src/frontend/features/pi/inboxGroups.ts:34-37` · function · ×1 files · ×2 uses

```ts
export function isInboxDue(row: SessionRow, { waiting, unread, running, workspaceJob, mergeFailure, openDecisions, factoryWork, hasSubagents }: SessionStatus, isUnmerged: boolean, now: number): boolean
```

<a id="interface-needOf"></a>

**`needOf`** · `src/frontend/features/pi/inboxGroups.ts:23-28` · function · ×1 files · ×1 uses

```ts
export function needOf(status: SessionStatus, group: InboxGroup): string | null
```

<a id="interface-useInboxSessions"></a>

**`useInboxSessions`** · `src/frontend/features/pi/inboxGroups.ts:40-50` · function · ×1 files · ×1 uses

```ts
export function useInboxSessions()
```

Every session with its status, merges and factory work included.

<a id="interface-workspaceStanding"></a>

**`workspaceStanding`** · `src/frontend/features/pi/inboxGroups.ts:30-32` · function · ×1 files · ×1 uses

```ts
export function workspaceStanding(workspace: ThreadWorkspace | null | undefined): Pick<SessionStatus, "workspaceJob" | "mergeFailure">
```
