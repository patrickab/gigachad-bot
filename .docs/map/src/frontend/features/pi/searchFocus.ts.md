# `src/frontend/features/pi/searchFocus.ts`

The session search hit a Pi transcript is showing: the picker sets it, the transcript scrolls to and paints it,…

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/lib/backend/api/index.ts`](../../lib/backend/api/index.ts.md)

## Imported by

- [`src/frontend/features/pi/PiSearchBar.tsx`](PiSearchBar.tsx.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](PiSessionPicker.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/pi/PiTranscript.tsx`](PiTranscript.tsx.md)
- [`src/frontend/features/pi/useSearchHighlights.ts`](useSearchHighlights.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PiSearchFocus`](#interface-PiSearchFocus) | interface | ×3 | ×6 |  | `src/frontend/features/pi/searchFocus.ts:14-21` |
| [`clearPiSearchHit`](#interface-clearPiSearchHit) | function | ×2 | ×2 |  | `src/frontend/features/pi/searchFocus.ts:55-57` |
| [`stepPiSearchHit`](#interface-stepPiSearchHit) | function | ×2 | ×3 | The next (`1`) or previous (`-1`) hit of the shown session, wrapping. | `src/frontend/features/pi/searchFocus.ts:49-53` |
| [`focusPiSearchHit`](#interface-focusPiSearchHit) | function | ×1 | ×1 | Show `hit` of `sessionId` for `query`; `listed` are the hits the search already has, the whole list follows. | `src/frontend/features/pi/searchFocus.ts:35-46` |
| [`usePiSearchFocus`](#interface-usePiSearchFocus) | function | ×1 | ×1 | The hit shown in `sessionId`, null when the search is not on that session. | `src/frontend/features/pi/searchFocus.ts:60-67` |

<a id="interface-PiSearchFocus"></a>

**`PiSearchFocus`** · `src/frontend/features/pi/searchFocus.ts:14-21` · interface · ×3 files · ×6 uses

```ts
export interface PiSearchFocus
```

<a id="interface-clearPiSearchHit"></a>

**`clearPiSearchHit`** · `src/frontend/features/pi/searchFocus.ts:55-57` · function · ×2 files · ×2 uses

```ts
export function clearPiSearchHit(): void
```

<a id="interface-stepPiSearchHit"></a>

**`stepPiSearchHit`** · `src/frontend/features/pi/searchFocus.ts:49-53` · function · ×2 files · ×3 uses

```ts
export function stepPiSearchHit(delta: 1 | -1): void
```

The next (`1`) or previous (`-1`) hit of the shown session, wrapping.

<a id="interface-focusPiSearchHit"></a>

**`focusPiSearchHit`** · `src/frontend/features/pi/searchFocus.ts:35-46` · function · ×1 files · ×1 uses

```ts
export function focusPiSearchHit(sessionId: string, query: string, hit: PiSessionMatch, listed: readonly PiSessionMatch[] = [hit]): void
```

Show `hit` of `sessionId` for `query`; `listed` are the hits the search already has, the whole list follows.

<a id="interface-usePiSearchFocus"></a>

**`usePiSearchFocus`** · `src/frontend/features/pi/searchFocus.ts:60-67` · function · ×1 files · ×1 uses

```ts
export function usePiSearchFocus(sessionId: string | null): PiSearchFocus | null
```

The hit shown in `sessionId`, null when the search is not on that session.
