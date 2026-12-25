# `src/frontend/features/editor/architecture/ArchitectureEdge.tsx`

Draws one connection of the architecture diagram and lets the user bend and label it.

Consumes:
- Shared edge geometry from a React context the surface fills: card rectangles, attachment points, libavoid routes and the allowed edits
- The line, its label placement and its pressable width from the shared diagram line
- Which cards are selected, from React Flow's store

Provides:
- The context contract through which the surface places connections and permits edits; no `edit` in it means read-only
- A bend preview during a drag and one saved bend when it ends, if the pointer moved the bend
- The connections of a selected card are lit

Invariants:
- A bend is the offset from the midpoint between the card centres along the normal of the line joining them, with or without a route, angled or curved
- A bend drag still running at unmount is stopped, so its window listeners do not leak

State:
- The label being typed; it reaches the model once, on Enter or when the field loses focus, and Escape discards it

Facts:
- While a connection has no route, a bent one is drawn as an elbow through its bend point that may cross cards
- Zoomed out, a label is cut to one line: it is drawn larger there, and a second line would reach the card above
- An arrow key moves the bend only across the connection; one pressed along it changes nothing
- The label input stops double clicks from bubbling, else selecting a word would restart the edit and drop the draft

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/components/diagram/DiagramLine.tsx`](../../../components/diagram/DiagramLine.tsx.md)
- [`src/frontend/components/diagram/useDiagramDetail.ts`](../../../components/diagram/useDiagramDetail.ts.md)
- [`src/frontend/features/editor/architecture/ArchitectureEdge.css`](ArchitectureEdge.css.md)
- [`src/frontend/features/editor/architecture/architectureFlow.ts`](architectureFlow.ts.md)
- [`src/frontend/features/editor/architecture/diagramGraph.ts`](diagramGraph.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useResetOnChange.ts`](../../../hooks/useResetOnChange.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/pointer.ts`](../../../lib/pointer.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`](ArchitectureDiagramSurface.tsx.md)
- [`src/frontend/features/editor/architecture/useEdgeGeometry.ts`](useEdgeGeometry.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ArchitectureEdge`](#interface-ArchitectureEdge) | function | ×1 | ×1 |  | `src/frontend/features/editor/architecture/ArchitectureEdge.tsx:88-189` |
| [`EdgeEdits`](#interface-EdgeEdits) | interface | ×1 | ×3 | What the surface lets a user do to a connection; absent when read-only. | `src/frontend/features/editor/architecture/ArchitectureEdge.tsx:25-31` |
| [`EdgeGeometry`](#interface-EdgeGeometry) | interface | ×1 | ×1 | Everything an edge needs to place itself: the live card rectangles and what was computed from them. | `src/frontend/features/editor/architecture/ArchitectureEdge.tsx:34-42` |
| [`EdgeGeometryContext`](#interface-EdgeGeometryContext) | constant | ×1 | ×2 |  | `src/frontend/features/editor/architecture/ArchitectureEdge.tsx:44` |

<a id="interface-ArchitectureEdge"></a>

**`ArchitectureEdge`** · `src/frontend/features/editor/architecture/ArchitectureEdge.tsx:88-189` · function · ×1 files · ×1 uses

```tsx
export function ArchitectureEdge({ id, source, target, data, selected }: EdgeProps<GraphFlowEdge>)
```

<a id="interface-EdgeEdits"></a>

**`EdgeEdits`** · `src/frontend/features/editor/architecture/ArchitectureEdge.tsx:25-31` · interface · ×1 files · ×3 uses

```tsx
export interface EdgeEdits
```

What the surface lets a user do to a connection; absent when read-only.

<a id="interface-EdgeGeometry"></a>

**`EdgeGeometry`** · `src/frontend/features/editor/architecture/ArchitectureEdge.tsx:34-42` · interface · ×1 files · ×1 uses

```tsx
export interface EdgeGeometry
```

Everything an edge needs to place itself: the live card rectangles and what was computed from them.

<a id="interface-EdgeGeometryContext"></a>

**`EdgeGeometryContext`** · `src/frontend/features/editor/architecture/ArchitectureEdge.tsx:44` · constant · ×1 files · ×2 uses

```tsx
export const EdgeGeometryContext
```
