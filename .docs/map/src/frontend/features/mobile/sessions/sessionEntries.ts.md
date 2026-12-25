# `src/frontend/features/mobile/sessions/sessionEntries.ts`

Merges agent sessions, chats and search hits into the one list the phone shows.

Consumes:
- Agent session rows and chat listings of the data layer
- The engine's thread search, which answers none for a query under 2 characters, and the backend's chat search
- The title and folder match shared with the desktop session picker

Provides:
- One row shape for both kinds of session, sorted newest first
- A search that finds agent sessions by content, title or folder, and chats through the chat search

Facts:
- A found chat shows even when the chat list does not have it yet, a found thread only when it is among the listed rows
- If either server search fails the content search fails, while agent sessions named by title or folder still show
- A chat search asks for 100 hits, the backend's ceiling

## Directory

- [`src/frontend/features/mobile/sessions/`](../sessions.md)

## Imports

- [`src/frontend/features/threads/threadSessions.ts`](../../threads/threadSessions.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/mobile/sessions/SessionList.tsx`](SessionList.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionEntry`](#interface-SessionEntry) | type | ×1 | ×5 |  | `src/frontend/features/mobile/sessions/sessionEntries.ts:22-24` |
| [`matchedEntries`](#interface-matchedEntries) | function | ×1 | ×1 | The agent sessions `query` names or whose content a search found, with the chats it found, newest first. | `src/frontend/features/mobile/sessions/sessionEntries.ts:46-51` |
| [`searchSessions`](#interface-searchSessions) | function | ×1 | ×1 | Threads and chats whose content holds `query`, asked of both server searches at once. | `src/frontend/features/mobile/sessions/sessionEntries.ts:54-60` |
| [`sessionEntries`](#interface-sessionEntries) | function | ×1 | ×1 | Agent sessions and chats as one list, newest first. | `src/frontend/features/mobile/sessions/sessionEntries.ts:41-43` |
| [`SessionMatch`](#interface-SessionMatch) | type | ×0 | ×0 | What a search found: a thread by its id, a chat with its listing. | `src/frontend/features/mobile/sessions/sessionEntries.ts:27` |

<a id="interface-SessionEntry"></a>

**`SessionEntry`** · `src/frontend/features/mobile/sessions/sessionEntries.ts:22-24` · type · ×1 files · ×5 uses

```ts
export type SessionEntry
```

<a id="interface-matchedEntries"></a>

**`matchedEntries`** · `src/frontend/features/mobile/sessions/sessionEntries.ts:46-51` · function · ×1 files · ×1 uses

```ts
export function matchedEntries(rows: readonly SessionRow[], query: string, matches: readonly SessionMatch[]): SessionEntry[]
```

The agent sessions `query` names or whose content a search found, with the chats it found, newest first.

<a id="interface-searchSessions"></a>

**`searchSessions`** · `src/frontend/features/mobile/sessions/sessionEntries.ts:54-60` · function · ×1 files · ×1 uses

```ts
export async function searchSessions(query: string, signal: AbortSignal): Promise<SessionMatch[]>
```

Threads and chats whose content holds `query`, asked of both server searches at once.

<a id="interface-sessionEntries"></a>

**`sessionEntries`** · `src/frontend/features/mobile/sessions/sessionEntries.ts:41-43` · function · ×1 files · ×1 uses

```ts
export function sessionEntries(rows: readonly SessionRow[], chats: readonly ChatListing[]): SessionEntry[]
```

Agent sessions and chats as one list, newest first.

<a id="interface-SessionMatch"></a>

**`SessionMatch`** · `src/frontend/features/mobile/sessions/sessionEntries.ts:27` · type · ×0 files · ×0 uses

```ts
export type SessionMatch
```

What a search found: a thread by its id, a chat with its listing.
