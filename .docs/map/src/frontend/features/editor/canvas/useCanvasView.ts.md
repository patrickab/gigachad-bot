# `src/frontend/features/editor/canvas/useCanvasView.ts`

Tracks what a tab's canvas mode shows: a canvas, the scratch canvas or a project's architecture diagram.

Consumes:
- The tab's workspace item, which is the only record of what is shown

Provides:
- The current view plus the actions to open a created canvas, close it or browse an architecture

Invariants:
- Canvas and architecture exclude each other, because both are derived from the tab's single workspace item

State:
- The selection lives in the tab; only the architecture's connection style is local state and starts as elbow

Facts:
- Closing a canvas returns to the scratch canvas of the tab's project
- An architecture path with an empty file part opens the project's first system, or its first entry with a view when it has no system

## Directory

- [`src/frontend/features/editor/canvas/`](../canvas.md)

## Imports

- [`src/frontend/contexts/TabContext.tsx`](../../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasWorkspace.tsx`](CanvasWorkspace.tsx.md)
- [`src/frontend/lib/domain/architecturePaths.ts`](../../../lib/domain/architecturePaths.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../../lib/domain/edgeRouting.ts.md)

## Imported by

- [`src/frontend/app/_components/TabContent.tsx`](../../../app/_components/TabContent.tsx.md)
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../../app/_components/WorkspaceSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useCanvasView`](#interface-useCanvasView) | function | ×2 | ×2 | Own which canvas or architecture a tab's canvas mode shows; selecting one clears the other. | `src/frontend/features/editor/canvas/useCanvasView.ts:24-49` |
| [`CanvasView`](#interface-CanvasView) | type | ×0 | ×0 | What a tab's canvas mode shows: one project's architecture (`graph/&lt;slug>/&lt;file>`, an empty file opens the first… | `src/frontend/features/editor/canvas/useCanvasView.ts:10-12` |

<a id="interface-useCanvasView"></a>

**`useCanvasView`** · `src/frontend/features/editor/canvas/useCanvasView.ts:24-49` · function · ×2 files · ×2 uses

```ts
export function useCanvasView(): CanvasViewState
```

Own which canvas or architecture a tab's canvas mode shows; selecting one clears the other.

<a id="interface-CanvasView"></a>

**`CanvasView`** · `src/frontend/features/editor/canvas/useCanvasView.ts:10-12` · type · ×0 files · ×0 uses

```ts
export type CanvasView
```

What a tab's canvas mode shows: one project's architecture (`graph/<slug>/<file>`, an empty file opens the first system), or a canvas.
