# `src/frontend/features/chat/useChatPicker.ts`

?

## Directory

- [`src/frontend/features/chat/`](../chat.md)

## Imports

- [`src/frontend/hooks/useDebouncedSearch.ts`](../../hooks/useDebouncedSearch.ts.md)
- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/chat/ChatPicker.tsx`](ChatPicker.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`QUERY_MAX_LENGTH`](#interface-QUERY_MAX_LENGTH) | constant | ×1 | ×1 | Longest query the backend searches for. | `src/frontend/features/chat/useChatPicker.ts:9` |
| [`useAllChats`](#interface-useAllChats) | function | ×1 | ×1 | Every chat of the login, read on mount; null until the read answers. | `src/frontend/features/chat/useChatPicker.ts:12-23` |
| [`useChatSearch`](#interface-useChatSearch) | function | ×1 | ×1 | Content hits of `query`, read once typing pauses; a superseded request is aborted. `hits` is null while they are read. | `src/frontend/features/chat/useChatPicker.ts:28-30` |

<a id="interface-QUERY_MAX_LENGTH"></a>

**`QUERY_MAX_LENGTH`** · `src/frontend/features/chat/useChatPicker.ts:9` · constant · ×1 files · ×1 uses

```ts
export const QUERY_MAX_LENGTH
```

Longest query the backend searches for.

<a id="interface-useAllChats"></a>

**`useAllChats`** · `src/frontend/features/chat/useChatPicker.ts:12-23` · function · ×1 files · ×1 uses

```ts
export function useAllChats(): { chats: ChatListing[] | null; error: string }
```

Every chat of the login, read on mount; null until the read answers.

<a id="interface-useChatSearch"></a>

**`useChatSearch`** · `src/frontend/features/chat/useChatPicker.ts:28-30` · function · ×1 files · ×1 uses

```ts
export function useChatSearch(query: string): { hits: ChatSearchHit[] | null; error: string }
```

Content hits of `query`, read once typing pauses; a superseded request is aborted. `hits` is null while they are read.
