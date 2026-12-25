# `src/frontend/features/editor/architecture/ArchitectureEdge.tsx`

Draws one connection of the architecture diagram, with its arrow, label and draggable bend handle.

Consumes:
- Shared edge geometry from a React context the surface fills: card rectangles, attachment points, libavoid routes and the allowed edits

Provides:
- The context contract through which the surface places connections and permits edits; no `edit` in it means read-only
- A bend preview during a drag and one saved bend when it ends, if the pointer moved the bend

Invariants:
- The meaning of a bend depends on the shape: offset from the midpoint between card centres when routed, from the endpoint line when curved and unrouted, from the middle lane when angled and unrouted
- A bend drag still running at unmount is stopped, so its window listeners do not leak

State:
- The label being typed; it reaches the model once, on Enter or when the field loses focus, and Escape discards it

Facts:
- The unrouted shapes are the fallback until libavoid has loaded, and after that for a connection it cannot route, such as one between an element and something inside it
- The unrouted curve puts its control point at twice the bend, because a quadratic Bézier does not pass through its control point
- Rough pencil strokes apply only to curved connections; angled ones are drawn crisp

## Directory

- [`src/frontend/features/editor/architecture/`](../architecture.md)

## Imports

- [`src/frontend/features/editor/architecture/architectureFlow.ts`](architectureFlow.ts.md)
- [`src/frontend/features/editor/architecture/architectureSketch.ts`](architectureSketch.ts.md)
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
| [`ArchitectureEdge`](#interface-ArchitectureEdge) | function | ×1 | ×1 |  | `src/frontend/features/editor/architecture/ArchitectureEdge.tsx:129-211` |
| [`EdgeEdits`](#interface-EdgeEdits) | interface | ×1 | ×3 | What the surface lets a user do to a connection; absent when read-only. | `src/frontend/features/editor/architecture/ArchitectureEdge.tsx:18-24` |
| [`EdgeGeometry`](#interface-EdgeGeometry) | interface | ×1 | ×1 | Everything an edge needs to place itself: the live card rectangles and what was computed from them. | `src/frontend/features/editor/architecture/ArchitectureEdge.tsx:27-35` |
| [`EdgeGeometryContext`](#interface-EdgeGeometryContext) | constant | ×1 | ×2 |  | `src/frontend/features/editor/architecture/ArchitectureEdge.tsx:37` |

<a id="interface-ArchitectureEdge"></a>

**`ArchitectureEdge`** · `src/frontend/features/editor/architecture/ArchitectureEdge.tsx:129-211` · function · ×1 files · ×1 uses

```tsx
export function ArchitectureEdge({ id, source, target, data, selected }: EdgeProps<GraphFlowEdge>)
```

<a id="interface-EdgeEdits"></a>

**`EdgeEdits`** · `src/frontend/features/editor/architecture/ArchitectureEdge.tsx:18-24` · interface · ×1 files · ×3 uses

```tsx
export interface EdgeEdits
```

What the surface lets a user do to a connection; absent when read-only.

<a id="interface-EdgeGeometry"></a>

**`EdgeGeometry`** · `src/frontend/features/editor/architecture/ArchitectureEdge.tsx:27-35` · interface · ×1 files · ×1 uses

```tsx
export interface EdgeGeometry
```

Everything an edge needs to place itself: the live card rectangles and what was computed from them.

<a id="interface-EdgeGeometryContext"></a>

**`EdgeGeometryContext`** · `src/frontend/features/editor/architecture/ArchitectureEdge.tsx:37` · constant · ×1 files · ×2 uses

```tsx
export const EdgeGeometryContext
```
