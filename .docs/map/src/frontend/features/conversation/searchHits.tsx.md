# `src/frontend/features/conversation/searchHits.tsx`

The bar over a transcript's search hits: steps through them, also with Enter and Shift+Enter, and clears them, also…

## Directory

- [`src/frontend/features/conversation/`](../conversation.md)

## Imports

- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/contexts/KeyScope.tsx`](../../contexts/KeyScope.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)

## Imported by

- [`src/frontend/features/chat/ChatContainer.tsx`](../chat/ChatContainer.tsx.md)
- [`src/frontend/features/pi/searchFocus.ts`](../pi/searchFocus.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useSearchHitsBar`](#interface-useSearchHitsBar) | function | ×2 | ×2 | The bar to put at the transcript's top edge, undefined without a search. | `src/frontend/features/conversation/searchHits.tsx:31-52` |

<a id="interface-useSearchHitsBar"></a>

**`useSearchHitsBar`** · `src/frontend/features/conversation/searchHits.tsx:31-52` · function · ×2 files · ×2 uses

```tsx
export function useSearchHitsBar({ index, count, onStep, onClear, transcriptRef }: SearchHits): ReactNode
```

The bar to put at the transcript's top edge, undefined without a search.
