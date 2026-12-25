# `src/frontend/features/pi/PiSearchBar.tsx`

Small bar above a thread's transcript for stepping through search hits and clearing the search

Consumes:
- The zero-based position of the shown hit, null when it is none of the counted ones, and the hit count from the thread's search

Provides:
- Position display with previous, next and clear actions, rendered as the header of the thread's search

Facts:
- It keeps no state and does not wrap around by itself: the search that renders it decides what a step does
- It takes no height in the layout and sticks to the top, so it floats over the transcript

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)

## Imported by

- [`src/frontend/features/pi/searchFocus.ts`](searchFocus.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SearchHitsBar`](#interface-SearchHitsBar) | function | ×1 | ×1 | Position of the shown hit (`index`, zero-based, null when it is none of them) among `count`, with previous, next and… | `src/frontend/features/pi/PiSearchBar.tsx:7-18` |

<a id="interface-SearchHitsBar"></a>

**`SearchHitsBar`** · `src/frontend/features/pi/PiSearchBar.tsx:7-18` · function · ×1 files · ×1 uses

```tsx
export function SearchHitsBar({ index, count, onStep, onClear }: { index: number | null; count: number; onStep: (delta: 1 | -1) => void; onClear: () => void })
```

Position of the shown hit (`index`, zero-based, null when it is none of them) among `count`, with previous, next and clear.
