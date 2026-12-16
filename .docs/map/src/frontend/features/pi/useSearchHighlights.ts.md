# `src/frontend/features/pi/useSearchHighlights.ts`

?

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/conversation/useTextHighlights.ts`](../conversation/useTextHighlights.ts.md)
- [`src/frontend/features/pi/searchFocus.ts`](searchFocus.ts.md)
- [`src/frontend/features/pi/searchMatch.ts`](searchMatch.ts.md)

## Imported by

- [`src/frontend/features/pi/PiTranscript.tsx`](PiTranscript.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ENTRY_TEXT`](#interface-ENTRY_TEXT) | constant | ×1 | ×1 | The transcript elements holding a message's text, tagged with its entry id. | `src/frontend/features/pi/useSearchHighlights.ts:9` |
| [`currentRange`](#interface-currentRange) | function | ×1 | ×1 | The shown hit's range, else null (its text is not rendered the way the host counted it). | `src/frontend/features/pi/useSearchHighlights.ts:25-28` |
| [`useSearchHighlights`](#interface-useSearchHighlights) | function | ×1 | ×1 | Paints every hit of the search in the mounted transcript and the shown one apart. Cleared with the search. | `src/frontend/features/pi/useSearchHighlights.ts:31-33` |

<a id="interface-ENTRY_TEXT"></a>

**`ENTRY_TEXT`** · `src/frontend/features/pi/useSearchHighlights.ts:9` · constant · ×1 files · ×1 uses

```ts
export const ENTRY_TEXT
```

The transcript elements holding a message's text, tagged with its entry id.

<a id="interface-currentRange"></a>

**`currentRange`** · `src/frontend/features/pi/useSearchHighlights.ts:25-28` · function · ×1 files · ×1 uses

```ts
export function currentRange(container: Element, search: PiSearchFocus): Range | null
```

The shown hit's range, else null (its text is not rendered the way the host counted it).

<a id="interface-useSearchHighlights"></a>

**`useSearchHighlights`** · `src/frontend/features/pi/useSearchHighlights.ts:31-33` · function · ×1 files · ×1 uses

```ts
export function useSearchHighlights(container: RefObject<HTMLElement | null>, search: PiSearchFocus | null): void
```

Paints every hit of the search in the mounted transcript and the shown one apart. Cleared with the search.
