# `src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx`

Draws a markmap code fence as a mind map with foldable branches, in a frame that the host supplies.

Markmap turns nested markdown into a mind map. The component only draws the map: the host's frame decides its size, pan and zoom, and is told where the drawn map lies. Printing a diagram reuses this file's markmap loading, map bounds and color roles.

Consumes:
- A `Frame` component from the host (contract in `diagramFrame.ts`), which gets the markdown fence, the map's bounds and the svg, and owns size, pan and zoom
- `code.css`, whose `gc-markmap` rules make the svg a 1px box at the map's origin with visible overflow
- The role colors on `<html>`, read at each draw through `themeColors.ts`: the `theme` prop must be the page's, and `paletteKey` must change when colors change within a theme
- The markmap libraries and KaTeX, loaded only when the first map is drawn because they are large
- The wait before a changed source is drawn, shared with mermaid diagrams: none for the source the component mounted with

Provides:
- A mind map with all branches open at first, whose bounds are reported to the frame after each layout: new content, a folded branch, a late-sized node
- The source as a code block when loading or drawing fails
- The markmap loader, the bounds with their margin and the color role table, which `diagramPrint.ts` uses to draw the same map for paper

Invariants:
- Markmap's own fitting, zoom and pan stay off: the frame alone moves the picture
- The svg stays a point at the map's origin that the map overflows, so the reported bounds are in the frame's picture coordinates and a layout change does not resize or move the svg
- The frame must keep its child mounted: the markmap instance is created once and stays bound to that svg
- Bounds equal to the previous ones keep the same object, so the frame does not react to a layout that changed nothing

State:
- The markmap instance, its svg, the last reported bounds and the failed flag live in the mounted component; the instance is destroyed on unmount

Facts:
- The instance's `renderData` is replaced to learn of layouts, because every layout goes through it (source comment)
- `window.katex` is set on load, or markmap fetches its own KaTeX from a CDN (source comment)
- `mapBounds` adds a margin for fold points and lines, which markmap's own rectangle does not count
- A failure is permanent for the mounted component: later code is shown as a code block too
- While a source grows the frame keeps the map drawn last, or gets no bounds yet, instead of showing the source
- Keeping the camera still when a branch is folded is the host frame's job (`PictureFrame.tsx` does it on a click on a fold point)

## Directory

- [`src/frontend/packages/chat-ui/src/`](../src.md)

## Imports

- [`src/frontend/packages/chat-ui/src/CodeBlock.tsx`](CodeBlock.tsx.md)
- [`src/frontend/packages/chat-ui/src/MermaidDiagram.tsx`](MermaidDiagram.tsx.md)
- [`src/frontend/packages/chat-ui/src/diagramFrame.ts`](diagramFrame.ts.md)
- [`src/frontend/packages/chat-ui/src/fenceCode.ts`](fenceCode.ts.md)
- [`src/frontend/packages/chat-ui/src/themeColors.ts`](themeColors.ts.md)

## Imported by

- [`src/frontend/packages/chat-ui/src/diagramPrint.ts`](diagramPrint.ts.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MarkmapDiagram`](#interface-MarkmapDiagram) | function | ×2 | ×1 | A markmap fence as a mind map in the host's color scheme, the source as a code block when it fails. Styled by… | `src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx:48-95` |
| [`MARKMAP_COLOR_ROLES`](#interface-MARKMAP_COLOR_ROLES) | constant | ×1 | ×1 | markmap's color variables and the role each takes. An unresolved role leaves markmap's default. | `src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx:23-28` |
| [`loadMarkmap`](#interface-loadMarkmap) | function | ×1 | ×1 | markmap, loaded on the first map: it and its d3 are large and most messages have none. | `src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx:37-41` |
| [`mapBounds`](#interface-mapBounds) | function | ×1 | ×1 |  | `src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx:43-45` |

<a id="interface-MarkmapDiagram"></a>

**`MarkmapDiagram`** · `src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx:48-95` · function · ×2 files · ×1 uses

```tsx
export function MarkmapDiagram({ code, theme, paletteKey, Frame }: { code: string; theme: ColorScheme; /** Changes when the role colors did within one theme: redraws. */ paletteKey?: string; Frame: DiagramFrame })
```

A markmap fence as a mind map in the host's color scheme, the source as a code block when it fails. Styled by `code.css`.

<a id="interface-MARKMAP_COLOR_ROLES"></a>

**`MARKMAP_COLOR_ROLES`** · `src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx:23-28` · constant · ×1 files · ×1 uses

```tsx
export const MARKMAP_COLOR_ROLES
```

markmap's color variables and the role each takes. An unresolved role leaves markmap's default.

<a id="interface-loadMarkmap"></a>

**`loadMarkmap`** · `src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx:37-41` · function · ×1 files · ×1 uses

```tsx
export async function loadMarkmap()
```

markmap, loaded on the first map: it and its d3 are large and most messages have none.

It takes KaTeX from `window`. Without one it fetches its own from a CDN and shows formulas as their source until then

<a id="interface-mapBounds"></a>

**`mapBounds`** · `src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx:43-45` · function · ×1 files · ×1 uses

```tsx
export function mapBounds({ state: { rect } }: Markmap): Bounds
```
