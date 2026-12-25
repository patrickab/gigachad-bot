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
- [`src/frontend/packages/chat-ui/src/fenceCode.ts`](fenceCode.ts.md)
- [`src/frontend/packages/chat-ui/src/themeColors.ts`](themeColors.ts.md)

## Imported by

- [`src/frontend/packages/chat-ui/src/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MarkmapDiagram`](#interface-MarkmapDiagram) | function | ×2 | ×1 | A markmap fence as a pannable, zoomable mind map in the host's color scheme, the source as a code block when it fails.… | `src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx:65-185` |
| [`MarkmapViewport`](#interface-MarkmapViewport) | interface | ×2 | ×1 | The map's viewport, for a host that moves its camera (e.g. keeps it centered while an embedding canvas zooms). The map… | `src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx:55-62` |

<a id="interface-MarkmapDiagram"></a>

**`MarkmapDiagram`** · `src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx:65-185` · function · ×2 files · ×1 uses

```tsx
export function MarkmapDiagram({ code, theme, viewportRef }: { code: string; theme: ColorScheme; viewportRef?: Ref<MarkmapViewport> })
```

A markmap fence as a pannable, zoomable mind map in the host's color scheme, the source as a code block when it fails. Styled by `code.css`.

<a id="interface-MarkmapViewport"></a>

**`MarkmapViewport`** · `src/frontend/packages/chat-ui/src/MarkmapDiagram.tsx:55-62` · interface · ×2 files · ×1 uses

```tsx
export interface MarkmapViewport
```

The map's viewport, for a host that moves its camera (e.g. keeps it centered while an embedding canvas zooms).
The map is a viewport pinned to its top-left corner, like React Flow.
