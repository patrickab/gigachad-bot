# `src/frontend/features/mobile/sessions/sessionEntries.ts`

The rows of the phone's sessions list: agent sessions (`SessionRow`, importable session files included) and chat…

## Directory

- [`src/frontend/features/mobile/sessions/`](../sessions.md)

## Imports

- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)

## Imported by

- [`src/frontend/features/mobile/sessions/SessionList.tsx`](SessionList.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SessionEntry`](#interface-SessionEntry) | type | ×1 | ×3 |  | `src/frontend/features/mobile/sessions/sessionEntries.ts:20-22` |
| [`matchedEntries`](#interface-matchedEntries) | function | ×1 | ×1 | The listed agent sessions a search found, with the chats it found, newest first. | `src/frontend/features/mobile/sessions/sessionEntries.ts:44-49` |
| [`searchSessions`](#interface-searchSessions) | function | ×1 | ×1 | Threads and chats whose content holds `query`, asked of both server searches at once. | `src/frontend/features/mobile/sessions/sessionEntries.ts:52-58` |
| [`sessionEntries`](#interface-sessionEntries) | function | ×1 | ×1 | Agent sessions and chats as one list, newest first. | `src/frontend/features/mobile/sessions/sessionEntries.ts:39-41` |
| [`SessionMatch`](#interface-SessionMatch) | type | ×0 | ×0 | What a search found: a thread by its id, a chat with its listing. | `src/frontend/features/mobile/sessions/sessionEntries.ts:25` |

<a id="interface-SessionEntry"></a>

**`SessionEntry`** · `src/frontend/features/mobile/sessions/sessionEntries.ts:20-22` · type · ×1 files · ×3 uses

```ts
export type SessionEntry
```

<a id="interface-matchedEntries"></a>

**`matchedEntries`** · `src/frontend/features/mobile/sessions/sessionEntries.ts:44-49` · function · ×1 files · ×1 uses

```ts
export function matchedEntries(rows: readonly SessionRow[], matches: readonly SessionMatch[]): SessionEntry[]
```

The listed agent sessions a search found, with the chats it found, newest first.

<a id="interface-searchSessions"></a>

**`searchSessions`** · `src/frontend/features/mobile/sessions/sessionEntries.ts:52-58` · function · ×1 files · ×1 uses

```ts
export async function searchSessions(query: string, signal: AbortSignal): Promise<SessionMatch[]>
```

Threads and chats whose content holds `query`, asked of both server searches at once.

<a id="interface-sessionEntries"></a>

**`sessionEntries`** · `src/frontend/features/mobile/sessions/sessionEntries.ts:39-41` · function · ×1 files · ×1 uses

```ts
export function sessionEntries(rows: readonly SessionRow[], chats: readonly ChatListing[]): SessionEntry[]
```

Agent sessions and chats as one list, newest first.

<a id="interface-SessionMatch"></a>

**`SessionMatch`** · `src/frontend/features/mobile/sessions/sessionEntries.ts:25` · type · ×0 files · ×0 uses

```ts
export type SessionMatch
```

What a search found: a thread by its id, a chat with its listing.
