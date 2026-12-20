# `src/frontend/features/pi/PiSearchBar.tsx`

The search hit bar at a thread transcript's top edge: the shown hit's position, previous, next and clear.

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)

## Imported by

- [`src/frontend/features/pi/searchFocus.ts`](searchFocus.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SearchHitsBar`](#interface-SearchHitsBar) | function | ×1 | ×1 | Position of the shown hit (`index`, zero-based) among `count`, with previous, next and clear. | `src/frontend/features/pi/PiSearchBar.tsx:7-18` |

<a id="interface-SearchHitsBar"></a>

**`SearchHitsBar`** · `src/frontend/features/pi/PiSearchBar.tsx:7-18` · function · ×1 files · ×1 uses

```tsx
export function SearchHitsBar({ index, count, onStep, onClear }: { index: number; count: number; onStep: (delta: 1 | -1) => void; onClear: () => void })
```

Position of the shown hit (`index`, zero-based) among `count`, with previous, next and clear.
