# `src/frontend/features/editor/architecture/architectureLabelWidth.ts`

Measures how wide an architecture card must be to show its whole title and kind label.

Consumes:
- The page's handwriting font and the title and kind CSS classes, which the hidden measuring spans copy

Provides:
- The narrowest width for a title and kind, never below the general minimum
- A promise that settles once fonts have loaded, after which callers must measure again

Invariants:
- The cached widths are dropped when fonts finish loading, since earlier ones were taken in the fallback font

State:
- Module-wide cache of widths per title and kind, and two hidden spans on the page body

Facts:
- The font is set on the spans explicitly because they live on the body, outside the surface that sets it
- Without a document (on the server) it answers the general minimum

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imported by

- [`src/frontend/features/editor/architecture/useArchitectureView.ts`](useArchitectureView.ts.md)
- [`src/frontend/features/editor/architecture/useCardFit.ts`](useCardFit.ts.md)
- [`src/frontend/features/editor/architecture/useSurfaceDrawing.ts`](useSurfaceDrawing.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`nodeMinWidth`](#interface-nodeMinWidth) | function | ×2 | ×2 | The narrowest a card can be and still show its whole heading and kind label. | `src/frontend/features/editor/architecture/architectureLabelWidth.ts:18-40` |
| [`NODE_MIN_WIDTH`](#interface-NODE_MIN_WIDTH) | constant | ×1 | ×1 | The narrowest card: resize floor and minimum drawn size; a card's labels raise it (`nodeMinWidth`). | `src/frontend/features/editor/architecture/architectureLabelWidth.ts:2` |
| [`labelFontsReady`](#interface-labelFontsReady) | constant | ×1 | ×1 | Settles when fonts load, then clears widths measured in the fallback font. Callers then re-measure. | `src/frontend/features/editor/architecture/architectureLabelWidth.ts:14-16` |

<a id="interface-nodeMinWidth"></a>

**`nodeMinWidth`** · `src/frontend/features/editor/architecture/architectureLabelWidth.ts:18-40` · function · ×2 files · ×2 uses

```ts
export function nodeMinWidth(title: string, kind: string): number
```

The narrowest a card can be and still show its whole heading and kind label.

<a id="interface-NODE_MIN_WIDTH"></a>

**`NODE_MIN_WIDTH`** · `src/frontend/features/editor/architecture/architectureLabelWidth.ts:2` · constant · ×1 files · ×1 uses

```ts
export const NODE_MIN_WIDTH
```

The narrowest card: resize floor and minimum drawn size; a card's labels raise it (`nodeMinWidth`).

<a id="interface-labelFontsReady"></a>

**`labelFontsReady`** · `src/frontend/features/editor/architecture/architectureLabelWidth.ts:14-16` · constant · ×1 files · ×1 uses

```ts
export const labelFontsReady: Promise<void>
```

Settles when fonts load, then clears widths measured in the fallback font. Callers then re-measure.
