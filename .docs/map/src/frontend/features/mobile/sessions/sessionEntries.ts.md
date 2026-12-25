# `src/frontend/features/mobile/sessions/sessionEntries.ts`

Merges agent sessions, chats and search hits into the one list the phone shows.

Consumes:
- Agent session rows and chat listings of the data layer
- The engine's thread search, which answers none for a query under 2 characters, and the backend's chat search
- The title and folder match shared with the desktop session picker
- The checkout rules of `threads/sessionCheckouts`, for an agent session's place and project

Provides:
- One row shape for both kinds of session, sorted newest first
- A search that finds agent sessions by content, title or folder, and chats through the chat search

Facts:
- A found chat shows even when the chat list does not have it yet, a found thread only when it is among the listed rows
- If either server search fails the content search fails, while agent sessions named by title or folder still show
- A chat search asks for 100 hits, the backend's ceiling
- An agent session's place is its checkout and named worktree; outside every checkout, or before the repositories are read, its abbreviated folder

## Directory

- [`src/frontend/features/mobile/sessions/`](../sessions.md)

## Imports

- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../../threads/sessionCheckouts.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../../threads/threadSessions.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/mobile/sessions/SessionsScreen.tsx`](SessionsScreen.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionEntry`](#interface-SessionEntry) | type | ×1 | ×5 |  | `src/frontend/features/mobile/sessions/sessionEntries.ts:25-27` |
| [`entryProject`](#interface-entryProject) | function | ×1 | ×2 | The project of an entry, null for a chat outside every project. | `src/frontend/features/mobile/sessions/sessionEntries.ts:67-74` |
| [`matchedEntries`](#interface-matchedEntries) | function | ×1 | ×1 | The agent sessions `query` names or whose content a search found, with the chats it found, newest first. | `src/frontend/features/mobile/sessions/sessionEntries.ts:51-56` |
| [`searchSessions`](#interface-searchSessions) | function | ×1 | ×1 | Threads and chats whose content holds `query`, asked of both server searches at once. | `src/frontend/features/mobile/sessions/sessionEntries.ts:77-83` |
| [`sessionEntries`](#interface-sessionEntries) | function | ×1 | ×1 | Agent sessions and chats as one list, newest first. | `src/frontend/features/mobile/sessions/sessionEntries.ts:46-48` |
| [`SessionMatch`](#interface-SessionMatch) | type | ×0 | ×0 | What a search found: a thread by its id, a chat with its listing. | `src/frontend/features/mobile/sessions/sessionEntries.ts:30` |

<a id="interface-SessionEntry"></a>

**`SessionEntry`** · `src/frontend/features/mobile/sessions/sessionEntries.ts:25-27` · type · ×1 files · ×5 uses

```ts
export type SessionEntry
```

<a id="interface-entryProject"></a>

**`entryProject`** · `src/frontend/features/mobile/sessions/sessionEntries.ts:67-74` · function · ×1 files · ×2 uses

```ts
export function entryProject(entry: SessionEntry, repositories: readonly PiRepository[]): Choice | null
```

The project of an entry, null for a chat outside every project.

- An agent session's is its checkout, worktrees under their main checkout; outside every checkout the folder it ran in
- A chat's is the checkout named like its project, so a project's chats and agent sessions stand together; else the project itself

<a id="interface-matchedEntries"></a>

**`matchedEntries`** · `src/frontend/features/mobile/sessions/sessionEntries.ts:51-56` · function · ×1 files · ×1 uses

```ts
export function matchedEntries(rows: readonly SessionRow[], query: string, matches: readonly SessionMatch[], repositories: readonly PiRepository[]): SessionEntry[]
```

The agent sessions `query` names or whose content a search found, with the chats it found, newest first.

<a id="interface-searchSessions"></a>

**`searchSessions`** · `src/frontend/features/mobile/sessions/sessionEntries.ts:77-83` · function · ×1 files · ×1 uses

```ts
export async function searchSessions(query: string, signal: AbortSignal): Promise<SessionMatch[]>
```

Threads and chats whose content holds `query`, asked of both server searches at once.

<a id="interface-sessionEntries"></a>

**`sessionEntries`** · `src/frontend/features/mobile/sessions/sessionEntries.ts:46-48` · function · ×1 files · ×1 uses

```ts
export function sessionEntries(rows: readonly SessionRow[], chats: readonly ChatListing[], repositories: readonly PiRepository[]): SessionEntry[]
```

Agent sessions and chats as one list, newest first.

<a id="interface-SessionMatch"></a>

**`SessionMatch`** · `src/frontend/features/mobile/sessions/sessionEntries.ts:30` · type · ×0 files · ×0 uses

```ts
export type SessionMatch
```

What a search found: a thread by its id, a chat with its listing.
