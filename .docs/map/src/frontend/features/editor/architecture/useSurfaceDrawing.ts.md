# `src/frontend/features/editor/architecture/useSurfaceDrawing.ts`

?

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/features/editor/architecture/architectureFlow.ts`](architectureFlow.ts.md)
- [`src/frontend/features/editor/architecture/architectureLabelWidth.ts`](architectureLabelWidth.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/drawing.ts`](../../../lib/drawing.ts.md)
- [`src/frontend/lib/pointer.ts`](../../../lib/pointer.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`](ArchitectureDiagramSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useSurfaceDrawing`](#interface-useSurfaceDrawing) | function | ×1 | ×1 | Pen drawing and the lasso. Drawing needs no tool: a closed pen stroke becomes a node (`addDraft`). The lasso is the one… | `src/frontend/features/editor/architecture/useSurfaceDrawing.ts:52-149` |
| [`drawnBox`](#interface-drawnBox) | function | ×0 | ×0 | The box a freehand loop encloses, in the points' own coordinate space (the surface passes flow coordinates). Null for… | `src/frontend/features/editor/architecture/useSurfaceDrawing.ts:23-36` |

<a id="interface-useSurfaceDrawing"></a>

**`useSurfaceDrawing`** · `src/frontend/features/editor/architecture/useSurfaceDrawing.ts:52-149` · function · ×1 files · ×1 uses

```ts
export function useSurfaceDrawing({ flow, viewportRef, readOnly, cards, selectNodes, setEdges, addDraft }: {
  flow: GraphFlowInstance | null
  viewportRef: RefObject<HTMLDivElement | null>
  readOnly: boolean
  cards: readonly RouteCard[]
  selectNodes: (ids: ReadonlySet<string>) => void
  setEdges: Dispatch<SetStateAction<GraphFlowEdge[]>>
  addDraft: (box: Rect) => void
})
```

Pen drawing and the lasso. Drawing needs no tool: a closed pen stroke becomes
a node (`addDraft`). The lasso is the one opt-in tool: its loop selects the
nodes whose centres it encloses. Points are sampled in screen pixels and
converted to flow space when the stroke ends.

<a id="interface-drawnBox"></a>

**`drawnBox`** · `src/frontend/features/editor/architecture/useSurfaceDrawing.ts:23-36` · function · ×0 files · ×0 uses

```ts
export function drawnBox(points: Point[]): Rect | null
```

The box a freehand loop encloses, in the points' own coordinate space (the
surface passes flow coordinates). Null for fewer than three points, an open
stroke (ends further apart than MAX_OPEN_GAP_RATIO of its length), or a loop
under MIN_DRAW_SIZE on both axes.
