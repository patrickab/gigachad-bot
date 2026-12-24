# `src/frontend/features/editor/canvas/SharedCanvas.tsx`

The canvas a visitor sees and edits after opening a share link.

It joins the same live collaboration as the owner, only through the share link's own routes.

Consumes:
- The share link's secret, which addresses the canvas instead of its path

Provides:
- A live, editable view of the owner's canvas, provided an undo-delete provider surrounds it; the share page mounts none, so the editor's add menu throws there

Facts:
- No project is passed on, so everything that needs one is missing: project images and PDFs, architecture windows and image paste

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/features/editor/canvas/CanvasEditor.tsx`](CanvasEditor.tsx.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)

## Imported by

- [`src/frontend/features/editor/canvas/LazyCanvas.ts`](LazyCanvas.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SharedCanvas`](#interface-SharedCanvas) | function | ×0 | ×0 | A canvas opened through a share link: the same collaboration as the owner's, through the link's routes. | `src/frontend/features/editor/canvas/SharedCanvas.tsx:8-10` |

<a id="interface-SharedCanvas"></a>

**`SharedCanvas`** · `src/frontend/features/editor/canvas/SharedCanvas.tsx:8-10` · function · ×0 files · ×0 uses

```tsx
export function SharedCanvas({ secret }: { secret: string })
```

A canvas opened through a share link: the same collaboration as the owner's, through the link's routes.
