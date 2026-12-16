# `src/frontend/packages/chat-ui/src/diagramPalette.ts`

Mirrors the role colors in palette.css (sRGB of the oklch palette). Hardcoded because mermaid can't parse oklch() and…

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
