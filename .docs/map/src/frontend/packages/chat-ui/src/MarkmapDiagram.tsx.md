# `src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx`

Draws a markmap code fence as a mind map the user can pan and zoom.

Markmap turns nested markdown into a mind map. The component works in chat messages and as an attachment on the canvas, where the host can move the map's camera so it follows the canvas zoom.

Consumes:
- The markmap libraries, loaded only when the first map appears because they are large
- A `[data-canvas-attachment]` ancestor, which marks canvas use and gives the map its height
- The host CSS variable `--markmap-height`, 400px when unset, outside the canvas
- The wait before a changed source is drawn, shared with mermaid diagrams
- The role colors on `<html>`, read at each draw through `themeColors.ts`: the `theme` prop must be the page's

Provides:
- A camera handle for the host: read pan and zoom, or center on a world point
- The original fence in `data-markdown-source`, so copying a selection yields the source
- The source as a code block when rendering fails

Invariants:
- Only new content is fitted to the frame on the canvas, a resize or theme switch keeps the user's pan and zoom
- Outside the canvas the map also refits on resize, until the wheel or a pointer press touches it; new content starts the refitting again
- The frame carries `data-own-wheel`, the literal of the desktop platform's `OWN_WHEEL_ATTRIBUTE`, or Ctrl+wheel over the map zooms the desktop app too

State:
- The markmap instance and its svg live in refs, outside React's rendering

Facts:
- A theme change draws the map again with the new role colors
- The camera is read from the private `__zoom` property d3 stores on the svg
- A failure is permanent for the mounted component: later code is shown as a code block too
- While the source grows the frame keeps the map drawn last, or stays empty, instead of showing the source
- Fitting never zooms below 0.5, so a large map can overflow its frame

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
