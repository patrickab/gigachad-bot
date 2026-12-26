# `src/frontend/hooks/useDebouncedSearch.ts`

React hook that runs a search once typing pauses and returns only the hits of the current query

Consumes:
- A search function that honours an abort signal and keeps a stable identity

Provides:
- Hits are null until the answer for exactly the current query is in, so results of an older query never show
- A failed search yields an empty hit list plus an error text

Facts:
- An inline search function restarts the debounce on every render
- Only the empty string asks nothing: the query is not trimmed here, so the caller has to trim it

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/lib/utils.ts`](../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/chat/useChatPicker.ts`](../features/chat/useChatPicker.ts.md)
- [`src/frontend/features/mobile/files/FileBrowser.tsx`](../features/mobile/files/FileBrowser.tsx.md)
- [`src/frontend/features/mobile/sessions/SessionsScreen.tsx`](../features/mobile/sessions/SessionsScreen.tsx.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](../features/pi/PiSessionPicker.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useDebouncedSearch`](#interface-useDebouncedSearch) | function | ×4 | ×4 | Hits of `query` (used as given), asked once typing pauses `delayMs`; a blank query asks nothing. `hits` is null until… | `src/frontend/hooks/useDebouncedSearch.ts:10-24` |

<a id="interface-useDebouncedSearch"></a>

**`useDebouncedSearch`** · `src/frontend/hooks/useDebouncedSearch.ts:10-24` · function · ×4 files · ×4 uses

```ts
export function useDebouncedSearch<T>(query: string, search: (query: string, signal: AbortSignal) => Promise<T[]>, delayMs = 200): { hits: T[] | null; error: string }
```

Hits of `query` (used as given), asked once typing pauses `delayMs`; a blank query asks nothing.
`hits` is null until the answer for this exact query is in, a superseded request is aborted. `search` must be stable.
