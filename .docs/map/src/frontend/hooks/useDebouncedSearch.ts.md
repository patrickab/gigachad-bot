# `src/frontend/hooks/useDebouncedSearch.ts`

?

## Directory

- [`src/frontend/hooks/`](../hooks.md)

## Imports

- [`src/frontend/lib/utils.ts`](../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/chat/useChatPicker.ts`](../features/chat/useChatPicker.ts.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](../features/pi/PiSessionPicker.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useDebouncedSearch`](#interface-useDebouncedSearch) | function | ×2 | ×2 | Hits of `query` (used as given), asked once typing pauses `delayMs`; a blank query asks nothing. `hits` is null until… | `src/frontend/hooks/useDebouncedSearch.ts:10-24` |

<a id="interface-useDebouncedSearch"></a>

**`useDebouncedSearch`** · `src/frontend/hooks/useDebouncedSearch.ts:10-24` · function · ×2 files · ×2 uses

```ts
export function useDebouncedSearch<T>(query: string, search: (query: string, signal: AbortSignal) => Promise<T[]>, delayMs = 200): { hits: T[] | null; error: string }
```

Hits of `query` (used as given), asked once typing pauses `delayMs`; a blank query asks nothing.
`hits` is null until the answer for this exact query is in, a superseded request is aborted. `search` must be stable.
