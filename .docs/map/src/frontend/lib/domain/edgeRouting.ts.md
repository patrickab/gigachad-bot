# `src/frontend/lib/domain/edgeRouting.ts`

Geometry of connection lines in diagrams, and the requests that have them routed around cards in the background

Routing a dense diagram takes seconds, so this file hands it to web workers and answers later. It also holds what needs no library: attachment points spread along card sides, elbow lines, rounded corners, arrowheads, and what is drawn until a route arrives.

Consumes:
- The routing worker `edgeRoutingWorker.ts`, which answers requests in the order they come
- `/libavoid.wasm`, whose absolute address it gives the worker

Provides:
- Two routers in workers of their own: one for whole diagrams, one for the few connections a drag moves
- One check whether routing is available
- Fallback geometry that needs no library, among it left-to-right routes that step around cards and share their last stretch per target
- The routing settings of left-to-right diagrams, which their layout sizes its gaps by
- The basic point and rectangle types that other viewport and canvas code builds on

Invariants:
- Takes only types from the worker file: a value import would put libavoid into every page that uses this geometry
- The worker file must not import this one as a value: the production build does not end on that loop

State:
- The started routers and the result of the availability check, module-wide for the page

Facts:
- A router's worker starts with its first request, so a page that never drags runs one
- A worker that fails with an uncaught error is given up for good: it logs once, and open and later requests answer null
- A connection missing from an answer could not be routed, e.g. one card lies inside the other
- The built worker reads its start-up configuration from the fragment of its URL; a browser that intercepts requests (agent-browser with `--allowed-domains`) drops the fragment, and connections stay unrouted there
- A stretched route ignores cards in its way; a caller that must not cross cards checks it
- Stepped routes to different targets can lie on each other

## Directory

- [`src/frontend/lib/domain/`](../domain.md)

## Imports

- [`src/frontend/lib/domain/edgeBend.ts`](edgeBend.ts.md)
- [`src/frontend/lib/domain/edgeRoutingWorker.ts`](edgeRoutingWorker.ts.md)
- [`src/frontend/lib/paths.ts`](../paths.ts.md)

## Imported by

- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/components/diagram/DiagramLine.tsx`](../../components/diagram/DiagramLine.tsx.md)
- [`src/frontend/components/diagram/PictureFrame.tsx`](../../components/diagram/PictureFrame.tsx.md)
- [`src/frontend/components/diagram/nestedNodes.ts`](../../components/diagram/nestedNodes.ts.md)
- [`src/frontend/components/diagram/useConnectionRoutes.ts`](../../components/diagram/useConnectionRoutes.ts.md)
- [`src/frontend/components/diagram/useSurfaceCamera.ts`](../../components/diagram/useSurfaceCamera.ts.md)
- [`src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`](../../features/editor/architecture/ArchitectureDiagramSurface.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureEdge.tsx`](../../features/editor/architecture/ArchitectureEdge.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureWindow.tsx`](../../features/editor/architecture/ArchitectureWindow.tsx.md)
- [`src/frontend/features/editor/architecture/graphEdits.ts`](../../features/editor/architecture/graphEdits.ts.md)
- [`src/frontend/features/editor/architecture/useEdgeGeometry.ts`](../../features/editor/architecture/useEdgeGeometry.ts.md)
- [`src/frontend/features/editor/architecture/useSurfaceDrawing.ts`](../../features/editor/architecture/useSurfaceDrawing.ts.md)
- [`src/frontend/features/editor/canvas/CanvasTextNote.tsx`](../../features/editor/canvas/CanvasTextNote.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/CanvasAttachmentWindow.tsx`](../../features/editor/canvas/attachments/CanvasAttachmentWindow.tsx.md)
- [`src/frontend/features/editor/canvas/attachments/canvasTransfer.ts`](../../features/editor/canvas/attachments/canvasTransfer.ts.md)
- [`src/frontend/features/editor/canvas/camera/liveCamera.ts`](../../features/editor/canvas/camera/liveCamera.ts.md)
- [`src/frontend/features/editor/canvas/camera/useCanvasCamera.ts`](../../features/editor/canvas/camera/useCanvasCamera.ts.md)
- [`src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx`](../../features/editor/canvas/selection/CanvasSelectionOverlay.tsx.md)
- [`src/frontend/features/editor/canvas/selection/useCanvasSelection.ts`](../../features/editor/canvas/selection/useCanvasSelection.ts.md)
- [`src/frontend/features/editor/snapViews.tsx`](../../features/editor/snapViews.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphSurface.tsx`](../../features/factory/panel/planGraph/PlanGraphSurface.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphCrossings.ts`](../../features/factory/panel/planGraph/planGraphCrossings.ts.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphLayout.ts`](../../features/factory/panel/planGraph/planGraphLayout.ts.md)
- [`src/frontend/features/mobile/files/architectureGeometry.ts`](../../features/mobile/files/architectureGeometry.ts.md)
- [`src/frontend/hooks/useCameraGestures.ts`](../../hooks/useCameraGestures.ts.md)
- [`src/frontend/hooks/useViewportReframe.ts`](../../hooks/useViewportReframe.ts.md)
- [`src/frontend/hooks/useWheelGestures.ts`](../../hooks/useWheelGestures.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](canvasDocument.ts.md)
- [`src/frontend/lib/domain/edgeRoutingWorker.ts`](edgeRoutingWorker.ts.md)
- [`src/frontend/lib/domain/viewport.ts`](viewport.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Point`](edgeBend.ts.md#interface-Point) | re-export | ×22 | ×77 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:12` |
| [`EdgeStyle`](#interface-EdgeStyle) | type | ×8 | ×11 | How connections are drawn: a preference of the window or canvas hosting the graph. | `src/frontend/lib/domain/edgeRouting.ts:15` |
| [`Rect`](edgeBend.ts.md#interface-Rect) | re-export | ×6 | ×15 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:12` |
| [`RouteCard`](#interface-RouteCard) | interface | ×5 | ×15 |  | `src/frontend/lib/domain/edgeRouting.ts:19-24` |
| [`centre`](edgeBend.ts.md#interface-centre) | re-export | ×4 | ×4 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:12` |
| [`RIGHTWARD_ROUTING`](#interface-RIGHTWARD_ROUTING) | constant | ×3 | ×3 | Of a left-to-right diagram with narrow gaps between its columns; its layout sizes those gaps by these. | `src/frontend/lib/domain/edgeRouting.ts:47` |
| [`Routes`](#interface-Routes) | type | ×3 | ×7 | Routes by connection id; a connection that cannot be routed is missing. | `src/frontend/lib/domain/edgeRouting.ts:57` |
| [`EdgeAttachment`](#interface-EdgeAttachment) | interface | ×2 | ×4 |  | `src/frontend/lib/domain/edgeRouting.ts:221-224` |
| [`RouteInput`](#interface-RouteInput) | interface | ×2 | ×3 | What to route: every connection around every card, all in one go. | `src/frontend/lib/domain/edgeRouting.ts:50-54` |
| [`bendPoint`](edgeBend.ts.md#interface-bendPoint) | re-export | ×2 | ×2 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:12` |
| [`polylineMidpoint`](#interface-polylineMidpoint) | function | ×2 | ×2 | The point halfway along a polyline. | `src/frontend/lib/domain/edgeRouting.ts:302-314` |
| [`CORNER_RADIUS`](#interface-CORNER_RADIUS) | constant | ×1 | ×1 | Orthogonal connector, like a flowchart: leave each card perpendicular to its side. Facing sides give a Z whose middle… | `src/frontend/lib/domain/edgeRouting.ts:329` |
| [`RouteEdge`](#interface-RouteEdge) | interface | ×1 | ×2 |  | `src/frontend/lib/domain/edgeRouting.ts:26-35` |
| [`RouteEnds`](#interface-RouteEnds) | interface | ×1 | ×1 | Two cards a route joins. | `src/frontend/lib/domain/edgeRouting.ts:122` |
| [`RouterName`](#interface-RouterName) | type | ×1 | ×2 | "settled" routes whole diagrams, "quick" the few connections a drag moves, which must not wait behind a whole diagram. | `src/frontend/lib/domain/edgeRouting.ts:60` |
| [`RoutingStyle`](#interface-RoutingStyle) | interface | ×1 | ×2 |  | `src/frontend/lib/domain/edgeRouting.ts:37-44` |
| [`Side`](#interface-Side) | type | ×1 | ×1 |  | `src/frontend/lib/domain/edgeRouting.ts:17` |
| [`arrowHeadPath`](#interface-arrowHeadPath) | function | ×1 | ×1 | Arrowhead at `tip`, pointing away from `from`: 10px wings spread 0.4 rad either side. | `src/frontend/lib/domain/edgeRouting.ts:317-324` |
| [`bendThrough`](edgeBend.ts.md#interface-bendThrough) | re-export | ×1 | ×3 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:12` |
| [`edgeAttachments`](#interface-edgeAttachments) | function | ×1 | ×2 | Slot points for every edge, keyed by edge id. An edge with an endpoint missing from `cards` is omitted. | `src/frontend/lib/domain/edgeRouting.ts:248-281` |
| [`isClearOfCards`](#interface-isClearOfCards) | function | ×1 | ×1 | Whether no segment of a right-angled route runs through a card. | `src/frontend/lib/domain/edgeRouting.ts:151-160` |
| [`loadRouter`](#interface-loadRouter) | function | ×1 | ×1 | Starts the settled router once; resolves false if it cannot route, leaving connections unrouted. | `src/frontend/lib/domain/edgeRouting.ts:76-79` |
| [`orthogonalRoute`](#interface-orthogonalRoute) | function | ×1 | ×1 | The unrouted elbow between two attach points; `axis` is the way a Z's middle lane slides, null for an L. | `src/frontend/lib/domain/edgeRouting.ts:332-352` |
| [`requestRoutes`](#interface-requestRoutes) | function | ×1 | ×1 | Routes in the background, in the order asked; null when routing is unavailable or failed. A router's worker starts with… | `src/frontend/lib/domain/edgeRouting.ts:67-71` |
| [`roundedPath`](#interface-roundedPath) | function | ×1 | ×2 | A polyline with each corner rounded off by up to `radius`, never more than half of either adjoining segment. | `src/frontend/lib/domain/edgeRouting.ts:284-299` |
| [`steppedRoute`](#interface-steppedRoute) | function | ×1 | ×1 | A right-angled route from the right side of `source` to the left side of `target` that steps past the columns in… | `src/frontend/lib/domain/edgeRouting.ts:194-210` |
| [`stretchedRoute`](#interface-stretchedRoute) | function | ×1 | ×1 | A right-angled route whose cards moved: its ends stay attached and its segments right-angled, cards in the way are… | `src/frontend/lib/domain/edgeRouting.ts:125-148` |
| [`normalOffset`](edgeBend.ts.md#interface-normalOffset) | re-export | ×0 | ×0 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:12` |
| [`normalPoint`](edgeBend.ts.md#interface-normalPoint) | re-export | ×0 | ×0 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:12` |

<a id="interface-Point"></a>

**`Point`** · `src/frontend/lib/domain/edgeRouting.ts:12` · re-export · ×22 files · ×77 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](edgeBend.ts.md#interface-Point)

<a id="interface-EdgeStyle"></a>

**`EdgeStyle`** · `src/frontend/lib/domain/edgeRouting.ts:15` · type · ×8 files · ×11 uses

```ts
export type EdgeStyle
```

How connections are drawn: a preference of the window or canvas hosting the graph.

<a id="interface-Rect"></a>

**`Rect`** · `src/frontend/lib/domain/edgeRouting.ts:12` · re-export · ×6 files · ×15 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](edgeBend.ts.md#interface-Rect)

<a id="interface-RouteCard"></a>

**`RouteCard`** · `src/frontend/lib/domain/edgeRouting.ts:19-24` · interface · ×5 files · ×15 uses

```ts
export interface RouteCard extends Rect
```

<a id="interface-centre"></a>

**`centre`** · `src/frontend/lib/domain/edgeRouting.ts:12` · re-export · ×4 files · ×4 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](edgeBend.ts.md#interface-centre)

<a id="interface-RIGHTWARD_ROUTING"></a>

**`RIGHTWARD_ROUTING`** · `src/frontend/lib/domain/edgeRouting.ts:47` · constant · ×3 files · ×3 uses

```ts
export const RIGHTWARD_ROUTING: RoutingStyle
```

Of a left-to-right diagram with narrow gaps between its columns; its layout sizes those gaps by these.

<a id="interface-Routes"></a>

**`Routes`** · `src/frontend/lib/domain/edgeRouting.ts:57` · type · ×3 files · ×7 uses

```ts
export type Routes
```

Routes by connection id; a connection that cannot be routed is missing.

<a id="interface-EdgeAttachment"></a>

**`EdgeAttachment`** · `src/frontend/lib/domain/edgeRouting.ts:221-224` · interface · ×2 files · ×4 uses

```ts
export interface EdgeAttachment
```

<a id="interface-RouteInput"></a>

**`RouteInput`** · `src/frontend/lib/domain/edgeRouting.ts:50-54` · interface · ×2 files · ×3 uses

```ts
export interface RouteInput
```

What to route: every connection around every card, all in one go.

<a id="interface-bendPoint"></a>

**`bendPoint`** · `src/frontend/lib/domain/edgeRouting.ts:12` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](edgeBend.ts.md#interface-bendPoint)

<a id="interface-polylineMidpoint"></a>

**`polylineMidpoint`** · `src/frontend/lib/domain/edgeRouting.ts:302-314` · function · ×2 files · ×2 uses

```ts
export function polylineMidpoint(points: readonly Point[]): Point
```

The point halfway along a polyline.

<a id="interface-CORNER_RADIUS"></a>

**`CORNER_RADIUS`** · `src/frontend/lib/domain/edgeRouting.ts:329` · constant · ×1 files · ×1 uses

```ts
export const CORNER_RADIUS
```

Orthogonal connector, like a flowchart: leave each card perpendicular to its
side. Facing sides give a Z whose middle lane `bend` shifts along the axis;
perpendicular sides give a single L. Corners are rounded.

<a id="interface-RouteEdge"></a>

**`RouteEdge`** · `src/frontend/lib/domain/edgeRouting.ts:26-35` · interface · ×1 files · ×2 uses

```ts
export interface RouteEdge
```

<a id="interface-RouteEnds"></a>

**`RouteEnds`** · `src/frontend/lib/domain/edgeRouting.ts:122` · interface · ×1 files · ×1 uses

```ts
export interface RouteEnds
```

Two cards a route joins.

<a id="interface-RouterName"></a>

**`RouterName`** · `src/frontend/lib/domain/edgeRouting.ts:60` · type · ×1 files · ×2 uses

```ts
export type RouterName
```

"settled" routes whole diagrams, "quick" the few connections a drag moves, which must not wait behind a whole diagram.

<a id="interface-RoutingStyle"></a>

**`RoutingStyle`** · `src/frontend/lib/domain/edgeRouting.ts:37-44` · interface · ×1 files · ×2 uses

```ts
export interface RoutingStyle
```

<a id="interface-Side"></a>

**`Side`** · `src/frontend/lib/domain/edgeRouting.ts:17` · type · ×1 files · ×1 uses

```ts
export type Side
```

<a id="interface-arrowHeadPath"></a>

**`arrowHeadPath`** · `src/frontend/lib/domain/edgeRouting.ts:317-324` · function · ×1 files · ×1 uses

```ts
export function arrowHeadPath(tip: Point, from: Point): string
```

Arrowhead at `tip`, pointing away from `from`: 10px wings spread 0.4 rad either side.

<a id="interface-bendThrough"></a>

**`bendThrough`** · `src/frontend/lib/domain/edgeRouting.ts:12` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](edgeBend.ts.md#interface-bendThrough)

<a id="interface-edgeAttachments"></a>

**`edgeAttachments`** · `src/frontend/lib/domain/edgeRouting.ts:248-281` · function · ×1 files · ×2 uses

```ts
export function edgeAttachments(cards: readonly RouteCard[], edges: ReadonlyArray<Pick<RouteEdge, "id" | "source" | "target">>): Map<string, EdgeAttachment>
```

Slot points for every edge, keyed by edge id. An edge with an endpoint
missing from `cards` is omitted.

<a id="interface-isClearOfCards"></a>

**`isClearOfCards`** · `src/frontend/lib/domain/edgeRouting.ts:151-160` · function · ×1 files · ×1 uses

```ts
export function isClearOfCards(route: readonly Point[], cards: readonly Rect[]): boolean
```

Whether no segment of a right-angled route runs through a card.

<a id="interface-loadRouter"></a>

**`loadRouter`** · `src/frontend/lib/domain/edgeRouting.ts:76-79` · function · ×1 files · ×1 uses

```ts
export function loadRouter(): Promise<boolean>
```

Starts the settled router once; resolves false if it cannot route, leaving connections unrouted.

<a id="interface-orthogonalRoute"></a>

**`orthogonalRoute`** · `src/frontend/lib/domain/edgeRouting.ts:332-352` · function · ×1 files · ×1 uses

```ts
export function orthogonalRoute(from: AttachPoint, to: AttachPoint, bend: number)
```

The unrouted elbow between two attach points; `axis` is the way a Z's middle lane slides, null for an L.

<a id="interface-requestRoutes"></a>

**`requestRoutes`** · `src/frontend/lib/domain/edgeRouting.ts:67-71` · function · ×1 files · ×1 uses

```ts
export function requestRoutes(name: RouterName, input: RouteInput): Promise<Routes | null>
```

Routes in the background, in the order asked; null when routing is unavailable or failed. A router's worker starts with its first request.

<a id="interface-roundedPath"></a>

**`roundedPath`** · `src/frontend/lib/domain/edgeRouting.ts:284-299` · function · ×1 files · ×2 uses

```ts
export function roundedPath(points: readonly Point[], radius: number): string
```

A polyline with each corner rounded off by up to `radius`, never more than half of either adjoining segment.

<a id="interface-steppedRoute"></a>

**`steppedRoute`** · `src/frontend/lib/domain/edgeRouting.ts:194-210` · function · ×1 files · ×1 uses

```ts
export function steppedRoute(source: Rect, target: Rect, cards: readonly Rect[]): Point[]
```

A right-angled route from the right side of `source` to the left side of `target` that steps past the columns in between.

Routes to one target share their last turn and stretch. `cards` are all of the diagram's, `source` and `target` among them.

<a id="interface-stretchedRoute"></a>

**`stretchedRoute`** · `src/frontend/lib/domain/edgeRouting.ts:125-148` · function · ×1 files · ×1 uses

```ts
export function stretchedRoute(route: Point[], before: RouteEnds, after: RouteEnds): Point[]
```

A right-angled route whose cards moved: its ends stay attached and its segments right-angled, cards in the way are ignored.

<a id="interface-normalOffset"></a>

**`normalOffset`** · `src/frontend/lib/domain/edgeRouting.ts:12` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](edgeBend.ts.md#interface-normalOffset)

<a id="interface-normalPoint"></a>

**`normalPoint`** · `src/frontend/lib/domain/edgeRouting.ts:12` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](edgeBend.ts.md#interface-normalPoint)
