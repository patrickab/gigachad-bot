# `src/frontend/lib/domain/edgeRouting.ts`

Computes the paths of connection lines in diagrams so they avoid cards and do not run on top of each other

Routing is done by libavoid, a WebAssembly library loaded once on demand. Until it has loaded, or when it cannot load, the same file supplies simpler geometry: attachment points spread along card sides, elbow lines, rounded corners and arrowheads. The user's bend of a line is a single offset, for which this file holds the conversion in both directions.

Consumes:
- `/libavoid.wasm`, served by the app itself
- libavoid's untyped interface: the package ships no usable typings, so the slice used is declared by hand

Provides:
- Right-angled routes for all connections of a diagram in one synchronous call
- A choice of style per call: ends on any card side, or strictly from a right side to a left side, with its own clearances
- Fallback geometry that needs no library
- The basic point and rectangle types that other viewport and canvas code builds on

Invariants:
- Connections that can come near each other must be routed in one call: libavoid can only nudge apart lines that share a router
- Every plain libavoid value created must be registered for deletion; the router frees its own shapes, pins and connectors
- A bend is measured from the midpoint of the card centres along the normal of source to target, so swapping the ends flips its sign

State:
- The loaded library and its load promise, module-wide for the page

Facts:
- In the rightward style all ends on a side share one pin and nudging spreads them; one pin per end made the search many times slower
- A failed load is remembered and never retried: it logs once and resolves false
- A null result means the library is not loaded; a connection missing from the result could not be routed, e.g. one card lies inside the other
- Frames that hold other cards are no obstacles: lines cross their border freely and attach at a given point, else the top centre
- Fallback lines may still cross each other and cards

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/paths.ts`](../paths.ts.md)

## Imported by

- [`src/frontend/components/diagram/nestedNodes.ts`](../../components/diagram/nestedNodes.ts.md)
- [`src/frontend/components/diagram/useConnectionRoutes.ts`](../../components/diagram/useConnectionRoutes.ts.md)
- [`src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`](../../features/editor/architecture/ArchitectureDiagramSurface.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureEdge.tsx`](../../features/editor/architecture/ArchitectureEdge.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureWindow.tsx`](../../features/editor/architecture/ArchitectureWindow.tsx.md)
- [`src/frontend/features/editor/architecture/graphEdits.ts`](../../features/editor/architecture/graphEdits.ts.md)
- [`src/frontend/features/editor/architecture/useEdgeGeometry.ts`](../../features/editor/architecture/useEdgeGeometry.ts.md)
- [`src/frontend/features/editor/architecture/useSurfaceDrawing.ts`](../../features/editor/architecture/useSurfaceDrawing.ts.md)
- [`src/frontend/features/editor/canvas/CanvasTextNote.tsx`](../../features/editor/canvas/CanvasTextNote.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAttachmentWindow.tsx`](../../features/editor/canvas/attachments/CanvasAttachmentWindow.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/canvasTransfer.ts`](../../features/editor/canvas/attachments/canvasTransfer.ts.md)
- [`src/frontend/features/editor/canvas/camera/CanvasDotGrid.tsx`](../../features/editor/canvas/camera/CanvasDotGrid.tsx.md)
- [`src/frontend/features/editor/canvas/camera/useCanvasCamera.ts`](../../features/editor/canvas/camera/useCanvasCamera.ts.md)
- [`src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx`](../../features/editor/canvas/selection/CanvasSelectionOverlay.tsx.md)
- [`src/frontend/features/editor/canvas/selection/useCanvasSelection.ts`](../../features/editor/canvas/selection/useCanvasSelection.ts.md)
- [`src/frontend/features/editor/canvas/useCanvasView.ts`](../../features/editor/canvas/useCanvasView.ts.md)
- [`src/frontend/features/mobile/files/architectureGeometry.ts`](../../features/mobile/files/architectureGeometry.ts.md)
- [`src/frontend/features/pi/planGraph/PlanGraphConnection.tsx`](../../features/pi/planGraph/PlanGraphConnection.tsx.md)
- [`src/frontend/features/pi/planGraph/PlanGraphSurface.tsx`](../../features/pi/planGraph/PlanGraphSurface.tsx.md)
- [`src/frontend/hooks/useViewportReframe.ts`](../../hooks/useViewportReframe.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](canvasDocument.ts.md)
- [`src/frontend/lib/domain/viewport.ts`](viewport.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Point`](#interface-Point) | interface | ×18 | ×52 |  | `src/frontend/lib/domain/edgeRouting.ts:12` |
| [`EdgeStyle`](#interface-EdgeStyle) | type | ×6 | ×12 | How connections are drawn: a preference of the window or canvas hosting the graph. | `src/frontend/lib/domain/edgeRouting.ts:10` |
| [`Rect`](#interface-Rect) | interface | ×4 | ×7 |  | `src/frontend/lib/domain/edgeRouting.ts:16-19` |
| [`RouteCard`](#interface-RouteCard) | interface | ×4 | ×12 |  | `src/frontend/lib/domain/edgeRouting.ts:21-26` |
| [`CORNER_RADIUS`](#interface-CORNER_RADIUS) | constant | ×2 | ×2 | Orthogonal connector, like a flowchart: leave each card perpendicular to its side. Facing sides give a Z whose middle… | `src/frontend/lib/domain/edgeRouting.ts:327` |
| [`EdgeAttachment`](#interface-EdgeAttachment) | interface | ×2 | ×3 |  | `src/frontend/lib/domain/edgeRouting.ts:219-222` |
| [`arrowHeadPath`](#interface-arrowHeadPath) | function | ×2 | ×4 | Arrowhead at `tip`, pointing away from `from`: 10px wings spread 0.4 rad either side. | `src/frontend/lib/domain/edgeRouting.ts:315-322` |
| [`bendPoint`](#interface-bendPoint) | constant | ×2 | ×2 | Where a connection with this bend passes: off the midpoint between the card centres, along the normal of the line… | `src/frontend/lib/domain/edgeRouting.ts:205` |
| [`centre`](#interface-centre) | constant | ×2 | ×2 |  | `src/frontend/lib/domain/edgeRouting.ts:190` |
| [`orthogonalRoute`](#interface-orthogonalRoute) | function | ×2 | ×2 | The unrouted elbow between two attach points; `axis` is the way a Z's middle lane slides, null for an L. | `src/frontend/lib/domain/edgeRouting.ts:330-350` |
| [`roundedPath`](#interface-roundedPath) | function | ×2 | ×2 | A polyline with each corner rounded off by up to `radius`, never more than half of either adjoining segment. | `src/frontend/lib/domain/edgeRouting.ts:282-297` |
| [`RoutingStyle`](#interface-RoutingStyle) | interface | ×1 | ×1 |  | `src/frontend/lib/domain/edgeRouting.ts:76-83` |
| [`bendThrough`](#interface-bendThrough) | constant | ×1 | ×1 | The bend that makes a connection pass `point`'s projection onto the normal: the inverse of `bendPoint`. | `src/frontend/lib/domain/edgeRouting.ts:208` |
| [`edgeAttachments`](#interface-edgeAttachments) | function | ×1 | ×3 | Slot points for every edge, keyed by edge id. An edge with an endpoint missing from `cards` is omitted. | `src/frontend/lib/domain/edgeRouting.ts:246-279` |
| [`loadRouter`](#interface-loadRouter) | function | ×1 | ×1 | Loads libavoid once; resolves false (and logs why) if it cannot load, leaving connections unrouted. | `src/frontend/lib/domain/edgeRouting.ts:91-100` |
| [`normalOffset`](#interface-normalOffset) | function | ×1 | ×1 | The offset that puts `normalPoint(a, b, offset)` level with `point`: its inverse. | `src/frontend/lib/domain/edgeRouting.ts:199-202` |
| [`normalPoint`](#interface-normalPoint) | function | ×1 | ×2 | The point `offset` off the midpoint of `a` and `b`, along the normal of the line joining them. | `src/frontend/lib/domain/edgeRouting.ts:193-196` |
| [`polylineMidpoint`](#interface-polylineMidpoint) | function | ×1 | ×1 | The point halfway along a polyline. | `src/frontend/lib/domain/edgeRouting.ts:300-312` |
| [`routeEdges`](#interface-routeEdges) | function | ×1 | ×2 | Routes every connection; null when libavoid has not loaded. A connection is missing from the result when it cannot be… | `src/frontend/lib/domain/edgeRouting.ts:108-188` |
| [`Side`](#interface-Side) | type | ×0 | ×0 |  | `src/frontend/lib/domain/edgeRouting.ts:14` |

<a id="interface-Point"></a>

**`Point`** · `src/frontend/lib/domain/edgeRouting.ts:12` · interface · ×18 files · ×52 uses

```ts
export interface Point
```

<a id="interface-EdgeStyle"></a>

**`EdgeStyle`** · `src/frontend/lib/domain/edgeRouting.ts:10` · type · ×6 files · ×12 uses

```ts
export type EdgeStyle
```

How connections are drawn: a preference of the window or canvas hosting the graph.

<a id="interface-Rect"></a>

**`Rect`** · `src/frontend/lib/domain/edgeRouting.ts:16-19` · interface · ×4 files · ×7 uses

```ts
export interface Rect extends Point
```

<a id="interface-RouteCard"></a>

**`RouteCard`** · `src/frontend/lib/domain/edgeRouting.ts:21-26` · interface · ×4 files · ×12 uses

```ts
export interface RouteCard extends Rect
```

<a id="interface-CORNER_RADIUS"></a>

**`CORNER_RADIUS`** · `src/frontend/lib/domain/edgeRouting.ts:327` · constant · ×2 files · ×2 uses

```ts
export const CORNER_RADIUS
```

Orthogonal connector, like a flowchart: leave each card perpendicular to its
side. Facing sides give a Z whose middle lane `bend` shifts along the axis;
perpendicular sides give a single L. Corners are rounded.

<a id="interface-EdgeAttachment"></a>

**`EdgeAttachment`** · `src/frontend/lib/domain/edgeRouting.ts:219-222` · interface · ×2 files · ×3 uses

```ts
export interface EdgeAttachment
```

<a id="interface-arrowHeadPath"></a>

**`arrowHeadPath`** · `src/frontend/lib/domain/edgeRouting.ts:315-322` · function · ×2 files · ×4 uses

```ts
export function arrowHeadPath(tip: Point, from: Point): string
```

Arrowhead at `tip`, pointing away from `from`: 10px wings spread 0.4 rad either side.

<a id="interface-bendPoint"></a>

**`bendPoint`** · `src/frontend/lib/domain/edgeRouting.ts:205` · constant · ×2 files · ×2 uses

```ts
export const bendPoint
```

Where a connection with this bend passes: off the midpoint between the card centres, along the normal of the line joining them.

<a id="interface-centre"></a>

**`centre`** · `src/frontend/lib/domain/edgeRouting.ts:190` · constant · ×2 files · ×2 uses

```ts
export const centre
```

<a id="interface-orthogonalRoute"></a>

**`orthogonalRoute`** · `src/frontend/lib/domain/edgeRouting.ts:330-350` · function · ×2 files · ×2 uses

```ts
export function orthogonalRoute(from: AttachPoint, to: AttachPoint, bend: number)
```

The unrouted elbow between two attach points; `axis` is the way a Z's middle lane slides, null for an L.

<a id="interface-roundedPath"></a>

**`roundedPath`** · `src/frontend/lib/domain/edgeRouting.ts:282-297` · function · ×2 files · ×2 uses

```ts
export function roundedPath(points: readonly Point[], radius: number): string
```

A polyline with each corner rounded off by up to `radius`, never more than half of either adjoining segment.

<a id="interface-RoutingStyle"></a>

**`RoutingStyle`** · `src/frontend/lib/domain/edgeRouting.ts:76-83` · interface · ×1 files · ×1 uses

```ts
export interface RoutingStyle
```

<a id="interface-bendThrough"></a>

**`bendThrough`** · `src/frontend/lib/domain/edgeRouting.ts:208` · constant · ×1 files · ×1 uses

```ts
export const bendThrough
```

The bend that makes a connection pass `point`'s projection onto the normal: the inverse of `bendPoint`.

<a id="interface-edgeAttachments"></a>

**`edgeAttachments`** · `src/frontend/lib/domain/edgeRouting.ts:246-279` · function · ×1 files · ×3 uses

```ts
export function edgeAttachments(cards: readonly RouteCard[], edges: ReadonlyArray<Pick<RouteEdge, "id" | "source" | "target">>): Map<string, EdgeAttachment>
```

Slot points for every edge, keyed by edge id. An edge with an endpoint
missing from `cards` is omitted.

<a id="interface-loadRouter"></a>

**`loadRouter`** · `src/frontend/lib/domain/edgeRouting.ts:91-100` · function · ×1 files · ×1 uses

```ts
export function loadRouter(wasmUrl = appPath("/libavoid.wasm")): Promise<boolean>
```

Loads libavoid once; resolves false (and logs why) if it cannot load, leaving connections unrouted.

<a id="interface-normalOffset"></a>

**`normalOffset`** · `src/frontend/lib/domain/edgeRouting.ts:199-202` · function · ×1 files · ×1 uses

```ts
export function normalOffset(a: Point, b: Point, point: Point): number
```

The offset that puts `normalPoint(a, b, offset)` level with `point`: its inverse.

<a id="interface-normalPoint"></a>

**`normalPoint`** · `src/frontend/lib/domain/edgeRouting.ts:193-196` · function · ×1 files · ×2 uses

```ts
export function normalPoint(a: Point, b: Point, offset: number): Point
```

The point `offset` off the midpoint of `a` and `b`, along the normal of the line joining them.

<a id="interface-polylineMidpoint"></a>

**`polylineMidpoint`** · `src/frontend/lib/domain/edgeRouting.ts:300-312` · function · ×1 files · ×1 uses

```ts
export function polylineMidpoint(points: readonly Point[]): Point
```

The point halfway along a polyline.

<a id="interface-routeEdges"></a>

**`routeEdges`** · `src/frontend/lib/domain/edgeRouting.ts:108-188` · function · ×1 files · ×2 uses

```ts
export function routeEdges(cards: readonly RouteCard[], edges: readonly RouteEdge[], style: RoutingStyle = DEFAULT_ROUTING): Map<string, Point[]> | null
```

Routes every connection; null when libavoid has not loaded. A connection is
missing from the result when it cannot be routed, e.g. one end inside the other.
Every card is an obstacle, frames are not: all connections share one router,
which is what lets libavoid see them all and nudge them apart.

<a id="interface-Side"></a>

**`Side`** · `src/frontend/lib/domain/edgeRouting.ts:14` · type · ×0 files · ×0 uses

```ts
export type Side
```
