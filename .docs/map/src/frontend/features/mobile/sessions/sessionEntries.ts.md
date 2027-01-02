# `src/frontend/features/mobile/sessions/sessionEntries.ts`

Merges agent sessions, chats and search hits into the one list the phone shows.

Consumes:
- Agent session rows and chat listings of the data layer
- The engine's thread search, which answers none for a query under 2 characters, and the backend's chat search
- The backend config's host access answer, which decides whether the thread search is asked
- The title and folder match shared with the desktop session picker
- The checkout rules of `threads/sessionCheckouts`, for an agent session's place and for the project of a session or chat
- The projects with their folders, which place a chat

Provides:
- One row shape for both kinds of session, sorted newest first
- A search that finds agent sessions by content, title or folder, and chats through the chat search
- For a login without host access the content search asks the chat search alone
- The project an entry is filtered under: the checkout of its folder, else the folder

Facts:
- The thread search is skipped because the backend refuses it to a login without host access, which would fail the chat search with it; it is still asked while the backend config is not loaded
- A found chat shows even when the chat list does not have it yet, a found thread only when it is among the listed rows
- A chat's folder is its project's: a project without one is a group of its own, and a chat outside every project has none
- If either asked server search fails the content search fails, while agent sessions named by title or folder still show
- A chat search asks for 100 hits, the backend's ceiling
- An agent session's place is its checkout and named worktree; outside every checkout, or before the repositories are read, its abbreviated folder

## Directory

- [`src/frontend/features/mobile/sessions/`](../sessions.md)

## Imports

- [`src/frontend/features/mobile/ui.tsx`](../ui.tsx.md)
- [`src/frontend/features/threads/sessionCheckouts.ts`](../../threads/sessionCheckouts.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../../threads/threadSessions.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/projects.ts`](../../../lib/domain/projects.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/mobile/sessions/SessionsScreen.tsx`](SessionsScreen.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionEntry`](#interface-SessionEntry) | type | ×1 | ×7 |  | `src/frontend/features/mobile/sessions/sessionEntries.ts:21-23` |
| [`entryProject`](#interface-entryProject) | function | ×1 | ×1 | The project of an entry: the checkout of its folder, else that folder. A chat's folder is its project's; a project… | `src/frontend/features/mobile/sessions/sessionEntries.ts:56-66` |
| [`matchedEntries`](#interface-matchedEntries) | function | ×1 | ×1 | The agent sessions `query` names by title or folder or `matches` holds, with the matched chats, newest first. | `src/frontend/features/mobile/sessions/sessionEntries.ts:45-50` |
| [`searchSessions`](#interface-searchSessions) | function | ×1 | ×1 | Threads and chats whose content holds `query`; chats alone for a login without host access. | `src/frontend/features/mobile/sessions/sessionEntries.ts:69-78` |
| [`sessionEntries`](#interface-sessionEntries) | function | ×1 | ×1 |  | `src/frontend/features/mobile/sessions/sessionEntries.ts:40-42` |
| [`SessionMatch`](#interface-SessionMatch) | type | ×0 | ×0 |  | `src/frontend/features/mobile/sessions/sessionEntries.ts:25` |

<a id="interface-SessionEntry"></a>

**`SessionEntry`** · `src/frontend/features/mobile/sessions/sessionEntries.ts:21-23` · type · ×1 files · ×7 uses

```ts
export type SessionEntry
```

<a id="interface-entryProject"></a>

**`entryProject`** · `src/frontend/features/mobile/sessions/sessionEntries.ts:56-66` · function · ×1 files · ×1 uses

```ts
export function entryProject(entry: SessionEntry, repositories: readonly PiRepository[], projects: readonly ProjectListItem[]): Choice | null
```

The project of an entry: the checkout of its folder, else that folder. A chat's folder is its project's; a project without
one is a group of its own, and a chat outside every project has none.

<a id="interface-matchedEntries"></a>

**`matchedEntries`** · `src/frontend/features/mobile/sessions/sessionEntries.ts:45-50` · function · ×1 files · ×1 uses

```ts
export function matchedEntries(rows: readonly SessionRow[], query: string, matches: readonly SessionMatch[], repositories: readonly PiRepository[]): SessionEntry[]
```

The agent sessions `query` names by title or folder or `matches` holds, with the matched chats, newest first.

<a id="interface-searchSessions"></a>

**`searchSessions`** · `src/frontend/features/mobile/sessions/sessionEntries.ts:69-78` · function · ×1 files · ×1 uses

```ts
export async function searchSessions(query: string, signal: AbortSignal): Promise<SessionMatch[]>
```

Threads and chats whose content holds `query`; chats alone for a login without host access.

<a id="interface-sessionEntries"></a>

**`sessionEntries`** · `src/frontend/features/mobile/sessions/sessionEntries.ts:40-42` · function · ×1 files · ×1 uses

```ts
export function sessionEntries(rows: readonly SessionRow[], chats: readonly ChatListing[], repositories: readonly PiRepository[]): SessionEntry[]
```

<a id="interface-SessionMatch"></a>

**`SessionMatch`** · `src/frontend/features/mobile/sessions/sessionEntries.ts:25` · type · ×0 files · ×0 uses

```ts
export type SessionMatch
```
