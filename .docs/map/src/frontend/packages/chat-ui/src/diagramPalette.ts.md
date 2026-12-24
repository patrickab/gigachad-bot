# `src/frontend/packages/chat-ui/src/diagramPalette.ts`

The app's dark and light colors as fixed RGB values for diagrams.

Diagrams use this hand-made copy instead of the oklch colors of the app's palette. The installed mermaid 13 takes plain oklch values too, but drops a color given as a CSS variable or with a calculation inside, as the palette's dark surfaces are written.

Consumes:
- The role colors in `palette.css`, copied by hand

Provides:
- Ink and surface colors for both color schemes in a format mermaid accepts

Invariants:
- Meant to equal the sRGB values of `palette.css`; nothing regenerates or checks them

Facts:
- The copy lags behind the palette: the dark ink colors match, but the dark surfaces and every light color except the faint ink differ (light ink is rgb(80, 77, 70) here, about rgb(49, 45, 39) in the palette)

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imported by

- [`src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx`](MarkmapDiagram.tsx.md)
- [`src/frontend/packages/chat-ui/src/MermaidDiagram.tsx`](MermaidDiagram.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DIAGRAM_DARK`](#interface-DIAGRAM_DARK) | constant | ×2 | ×3 | Mirrors the role colors in palette.css (sRGB of the oklch palette). Hardcoded because mermaid can't parse oklch() and… | `src/frontend/packages/chat-ui/src/diagramPalette.ts:4-8` |
| [`DIAGRAM_LIGHT`](#interface-DIAGRAM_LIGHT) | constant | ×1 | ×1 |  | `src/frontend/packages/chat-ui/src/diagramPalette.ts:9-13` |

<a id="interface-DIAGRAM_DARK"></a>

**`DIAGRAM_DARK`** · `src/frontend/packages/chat-ui/src/diagramPalette.ts:4-8` · constant · ×2 files · ×3 uses

```ts
export const DIAGRAM_DARK
```

Mirrors the role colors in palette.css (sRGB of the oklch palette). Hardcoded because mermaid
can't parse oklch() and the browser preserves it through getComputedStyle/canvas. If the
palette warmth is retuned in palette.css, regenerate these to match.

<a id="interface-DIAGRAM_LIGHT"></a>

**`DIAGRAM_LIGHT`** · `src/frontend/packages/chat-ui/src/diagramPalette.ts:9-13` · constant · ×1 files · ×1 uses

```ts
export const DIAGRAM_LIGHT
```
