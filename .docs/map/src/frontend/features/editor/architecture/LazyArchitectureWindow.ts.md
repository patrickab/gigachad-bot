# `src/frontend/features/editor/architecture/LazyArchitectureWindow.ts`

Loads the architecture window on demand, so its heavy diagram libraries stay out of other bundles.

Consumes:
- The architecture window module, loaded in the browser only

Provides:
- The architecture window as a lazily loaded component, never rendered on the server

Invariants:
- Importers use this module instead of the window itself: a static import pulls React Flow, libavoid and the diagram surface into their bundle

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/features/editor/architecture/ArchitectureWindow.tsx`](ArchitectureWindow.tsx.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAttachmentWindow.tsx`](../canvas/attachments/CanvasAttachmentWindow.tsx.md)
- [`src/frontend/features/editor/snapViews.tsx`](../snapViews.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LazyArchitectureWindow`](#interface-LazyArchitectureWindow) | constant | ×3 | ×3 | Own module, like LazyAnnotatedPdfViewer: a static import would pull React Flow, libavoid and the diagram surface into… | `src/frontend/features/editor/architecture/LazyArchitectureWindow.ts:6-9` |

<a id="interface-LazyArchitectureWindow"></a>

**`LazyArchitectureWindow`** · `src/frontend/features/editor/architecture/LazyArchitectureWindow.ts:6-9` · constant · ×3 files · ×3 uses

```ts
export const LazyArchitectureWindow
```

Own module, like LazyAnnotatedPdfViewer: a static import would pull React Flow, libavoid and the diagram surface into every importer's bundle.
