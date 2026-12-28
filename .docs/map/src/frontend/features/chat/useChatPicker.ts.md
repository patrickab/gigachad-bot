# `src/frontend/features/chat/useChatPicker.ts`

Loads the chat picker's data: the login's listed chats and search hits in their content.

Consumes:
- The backend's chat listing and full-text chat search

Provides:
- The chats the backend lists (files and folders whose name starts with `_` are left out), read once per mount
- Up to 20 chats whose content holds a query, each with its matches, read once typing pauses
- The query as searched, trimmed and cut, so a caller highlights exactly that

Invariants:
- Queries are cut to 200 characters, the longest the backend searches for

Facts:
- Null means still loading; a failed listing gives an empty list with an error

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/hooks/useDebouncedSearch.ts`](../../hooks/useDebouncedSearch.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/chat/ChatPicker.tsx`](ChatPicker.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useAllChats`](#interface-useAllChats) | function | ×1 | ×1 | `chats` is null until they are read. | `src/frontend/features/chat/useChatPicker.ts:14-25` |
| [`useChatSearch`](#interface-useChatSearch) | function | ×1 | ×1 | Content hits of `query`, searched once typing pauses; `hits` is null until they are read. The answered `query` is the… | `src/frontend/features/chat/useChatPicker.ts:33-36` |

<a id="interface-useAllChats"></a>

**`useAllChats`** · `src/frontend/features/chat/useChatPicker.ts:14-25` · function · ×1 files · ×1 uses

```ts
export function useAllChats(): { chats: ChatListing[] | null; error: string }
```

`chats` is null until they are read.

<a id="interface-useChatSearch"></a>

**`useChatSearch`** · `src/frontend/features/chat/useChatPicker.ts:33-36` · function · ×1 files · ×1 uses

```ts
export function useChatSearch(query: string): { query: string; hits: ChatSearchHit[] | null; error: string }
```

Content hits of `query`, searched once typing pauses; `hits` is null until they are read.
The answered `query` is the one searched for: trimmed and cut to the longest the backend takes.
