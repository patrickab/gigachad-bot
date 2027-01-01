# `src/frontend/lib/domain/edgeRouting.ts`

Geometry of connection lines in diagrams, and the requests that have them routed around cards in the background

Routing a dense diagram takes seconds, so this file hands it to web workers and answers later. It also holds what needs no library: attachment points spread along card sides, elbow lines, rounded corners, arrowheads, and what is drawn until a route arrives.

Consumes:
- The routing worker `edgeRoutingWorker.ts`, which answers requests in the order they come, with the request and answer types of `libavoidRouting.ts`
- `/libavoid.wasm`, whose absolute address it gives the worker

Provides:
- Two routers in workers of their own: one for whole diagrams, one for the few connections a drag moves
- One check whether routing is available
- Fallback geometry that needs no library, among it left-to-right routes that step around cards and share their last stretch per target
- The routing settings of left-to-right diagrams
- The basic point and rectangle types that other viewport and canvas code builds on

Invariants:
- Takes only types from `libavoidRouting.ts`: a value import would put libavoid into every page that uses this geometry
- `libavoidRouting.ts` takes only types from this file: `next build` does not end when a worker imports the module that starts it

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
- [`src/frontend/lib/domain/libavoidRouting.ts`](libavoidRouting.ts.md)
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
- [`src/frontend/features/editor/canvas/camera/CanvasMinimap.tsx`](../../features/editor/canvas/camera/CanvasMinimap.tsx.md)
- [`src/frontend/features/editor/canvas/camera/liveCamera.ts`](../../features/editor/canvas/camera/liveCamera.ts.md)
- [`src/frontend/features/editor/canvas/camera/useCanvasCamera.ts`](../../features/editor/canvas/camera/useCanvasCamera.ts.md)
- [`src/frontend/features/editor/canvas/diagram/DiagramControls.tsx`](../../features/editor/canvas/diagram/DiagramControls.tsx.md)
- [`src/frontend/features/editor/canvas/diagram/DiagramLayer.tsx`](../../features/editor/canvas/diagram/DiagramLayer.tsx.md)
- [`src/frontend/features/editor/canvas/diagram/useDiagram.ts`](../../features/editor/canvas/diagram/useDiagram.ts.md)
- [`src/frontend/features/editor/canvas/ink/recognizeShape.ts`](../../features/editor/canvas/ink/recognizeShape.ts.md)
- [`src/frontend/features/editor/canvas/selection/CanvasSelectionOverlay.tsx`](../../features/editor/canvas/selection/CanvasSelectionOverlay.tsx.md)
- [`src/frontend/features/editor/canvas/selection/useCanvasSelection.ts`](../../features/editor/canvas/selection/useCanvasSelection.ts.md)
- [`src/frontend/features/editor/snapViews.tsx`](../../features/editor/snapViews.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/PlanGraphSurface.tsx`](../../features/factory/panel/planGraph/PlanGraphSurface.tsx.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphCrossings.ts`](../../features/factory/panel/planGraph/planGraphCrossings.ts.md)
- [`src/frontend/features/factory/panel/planGraph/planGraphLayout.ts`](../../features/factory/panel/planGraph/planGraphLayout.ts.md)
- [`src/frontend/features/mobile/files/architectureGeometry.ts`](../../features/mobile/files/architectureGeometry.ts.md)
- [`src/frontend/features/settings/NetworkMap.tsx`](../../features/settings/NetworkMap.tsx.md)
- [`src/frontend/hooks/useCameraGestures.ts`](../../hooks/useCameraGestures.ts.md)
- [`src/frontend/hooks/useViewportReframe.ts`](../../hooks/useViewportReframe.ts.md)
- [`src/frontend/lib/canvasExport.ts`](../canvasExport.ts.md)
- [`src/frontend/lib/diagramDrawing.ts`](../diagramDrawing.ts.md)
- [`src/frontend/lib/domain/canvasDocument.ts`](canvasDocument.ts.md)
- [`src/frontend/lib/domain/diagramGeometry.ts`](diagramGeometry.ts.md)
- [`src/frontend/lib/domain/libavoidRouting.ts`](libavoidRouting.ts.md)
- [`src/frontend/lib/domain/viewport.ts`](viewport.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Point`](edgeBend.ts.md#interface-Point) | re-export | ×26 | ×98 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:7` |
| [`Rect`](edgeBend.ts.md#interface-Rect) | re-export | ×9 | ×19 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:7` |
| [`EdgeStyle`](#interface-EdgeStyle) | type | ×8 | ×11 | How connections are drawn: a preference of the window or canvas hosting the graph. | `src/frontend/lib/domain/edgeRouting.ts:10` |
| [`RouteCard`](#interface-RouteCard) | interface | ×5 | ×16 |  | `src/frontend/lib/domain/edgeRouting.ts:14-19` |
| [`centre`](edgeBend.ts.md#interface-centre) | re-export | ×4 | ×4 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:7` |
| [`RIGHTWARD_ROUTING`](#interface-RIGHTWARD_ROUTING) | constant | ×3 | ×3 | For a left-to-right diagram with narrow gaps between its columns. | `src/frontend/lib/domain/edgeRouting.ts:42` |
| [`Routes`](#interface-Routes) | type | ×3 | ×7 | Routes by connection id; a connection that cannot be routed is missing. | `src/frontend/lib/domain/edgeRouting.ts:51` |
| [`Side`](#interface-Side) | type | ×3 | ×10 |  | `src/frontend/lib/domain/edgeRouting.ts:12` |
| [`polylineMidpoint`](#interface-polylineMidpoint) | function | ×3 | ×3 | The point halfway along a polyline. | `src/frontend/lib/domain/edgeRouting.ts:294-306` |
| [`EdgeAttachment`](#interface-EdgeAttachment) | interface | ×2 | ×4 |  | `src/frontend/lib/domain/edgeRouting.ts:213-216` |
| [`RouteInput`](#interface-RouteInput) | interface | ×2 | ×3 |  | `src/frontend/lib/domain/edgeRouting.ts:44-48` |
| [`arrowHeadPath`](#interface-arrowHeadPath) | function | ×2 | ×2 | Arrowhead at `tip`, pointing away from `from`: 10px wings spread 0.4 rad either side. | `src/frontend/lib/domain/edgeRouting.ts:309-316` |
| [`bendPoint`](edgeBend.ts.md#interface-bendPoint) | re-export | ×2 | ×2 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:7` |
| [`roundedPath`](#interface-roundedPath) | function | ×2 | ×3 | A polyline with each corner rounded off by up to `radius`, never more than half of either adjoining segment. | `src/frontend/lib/domain/edgeRouting.ts:276-291` |
| [`CORNER_RADIUS`](#interface-CORNER_RADIUS) | constant | ×1 | ×1 |  | `src/frontend/lib/domain/edgeRouting.ts:318` |
| [`RouteEdge`](#interface-RouteEdge) | interface | ×1 | ×3 |  | `src/frontend/lib/domain/edgeRouting.ts:21-30` |
| [`RouteEnds`](#interface-RouteEnds) | interface | ×1 | ×1 | Two cards a route joins. | `src/frontend/lib/domain/edgeRouting.ts:116` |
| [`RouterName`](#interface-RouterName) | type | ×1 | ×2 | "settled" routes whole diagrams, "quick" the few connections a drag moves, which must not wait behind a whole diagram. | `src/frontend/lib/domain/edgeRouting.ts:54` |
| [`RoutingStyle`](#interface-RoutingStyle) | interface | ×1 | ×3 |  | `src/frontend/lib/domain/edgeRouting.ts:32-39` |
| [`bendThrough`](edgeBend.ts.md#interface-bendThrough) | re-export | ×1 | ×3 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:7` |
| [`edgeAttachments`](#interface-edgeAttachments) | function | ×1 | ×2 | Unrouted ends for every edge, keyed by edge id: edges sharing a card side get their own point on it. An edge with an… | `src/frontend/lib/domain/edgeRouting.ts:240-273` |
| [`isClearOfCards`](#interface-isClearOfCards) | function | ×1 | ×1 | Whether no segment of a right-angled route runs through a card. | `src/frontend/lib/domain/edgeRouting.ts:145-154` |
| [`loadRouter`](#interface-loadRouter) | function | ×1 | ×1 | Starts the settled router ahead of its first request; resolves false if it cannot route. | `src/frontend/lib/domain/edgeRouting.ts:70-73` |
| [`orthogonalRoute`](#interface-orthogonalRoute) | function | ×1 | ×1 | The unrouted elbow between two attach points: a Z between facing sides, whose middle lane `bend` shifts, else an L.… | `src/frontend/lib/domain/edgeRouting.ts:324-344` |
| [`requestRoutes`](#interface-requestRoutes) | function | ×1 | ×1 | Routes in the background, in the order asked; null when routing is unavailable or failed. | `src/frontend/lib/domain/edgeRouting.ts:61-65` |
| [`steppedRoute`](#interface-steppedRoute) | function | ×1 | ×1 | A right-angled route from the right side of `source` to the left side of `target` that steps past the cards in between. | `src/frontend/lib/domain/edgeRouting.ts:188-204` |
| [`stretchedRoute`](#interface-stretchedRoute) | function | ×1 | ×1 | A right-angled route after its cards moved: still attached and right-angled, but ignoring cards in the way. | `src/frontend/lib/domain/edgeRouting.ts:119-142` |
| [`normalOffset`](edgeBend.ts.md#interface-normalOffset) | re-export | ×0 | ×0 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:7` |
| [`normalPoint`](edgeBend.ts.md#interface-normalPoint) | re-export | ×0 | ×0 | from src/frontend/lib/domain/edgeBend.ts | `src/frontend/lib/domain/edgeRouting.ts:7` |

<a id="interface-Point"></a>

**`Point`** · `src/frontend/lib/domain/edgeRouting.ts:7` · re-export · ×26 files · ×98 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](edgeBend.ts.md#interface-Point)

<a id="interface-Rect"></a>

**`Rect`** · `src/frontend/lib/domain/edgeRouting.ts:7` · re-export · ×9 files · ×19 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](edgeBend.ts.md#interface-Rect)

<a id="interface-EdgeStyle"></a>

**`EdgeStyle`** · `src/frontend/lib/domain/edgeRouting.ts:10` · type · ×8 files · ×11 uses

```ts
export type EdgeStyle
```

How connections are drawn: a preference of the window or canvas hosting the graph.

<a id="interface-RouteCard"></a>

**`RouteCard`** · `src/frontend/lib/domain/edgeRouting.ts:14-19` · interface · ×5 files · ×16 uses

```ts
export interface RouteCard extends Rect
```

<a id="interface-centre"></a>

**`centre`** · `src/frontend/lib/domain/edgeRouting.ts:7` · re-export · ×4 files · ×4 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](edgeBend.ts.md#interface-centre)

<a id="interface-RIGHTWARD_ROUTING"></a>

**`RIGHTWARD_ROUTING`** · `src/frontend/lib/domain/edgeRouting.ts:42` · constant · ×3 files · ×3 uses

```ts
export const RIGHTWARD_ROUTING: RoutingStyle
```

For a left-to-right diagram with narrow gaps between its columns.

<a id="interface-Routes"></a>

**`Routes`** · `src/frontend/lib/domain/edgeRouting.ts:51` · type · ×3 files · ×7 uses

```ts
export type Routes
```

Routes by connection id; a connection that cannot be routed is missing.

<a id="interface-Side"></a>

**`Side`** · `src/frontend/lib/domain/edgeRouting.ts:12` · type · ×3 files · ×10 uses

```ts
export type Side
```

<a id="interface-polylineMidpoint"></a>

**`polylineMidpoint`** · `src/frontend/lib/domain/edgeRouting.ts:294-306` · function · ×3 files · ×3 uses

```ts
export function polylineMidpoint(points: readonly Point[]): Point
```

The point halfway along a polyline.

<a id="interface-EdgeAttachment"></a>

**`EdgeAttachment`** · `src/frontend/lib/domain/edgeRouting.ts:213-216` · interface · ×2 files · ×4 uses

```ts
export interface EdgeAttachment
```

<a id="interface-RouteInput"></a>

**`RouteInput`** · `src/frontend/lib/domain/edgeRouting.ts:44-48` · interface · ×2 files · ×3 uses

```ts
export interface RouteInput
```

<a id="interface-arrowHeadPath"></a>

**`arrowHeadPath`** · `src/frontend/lib/domain/edgeRouting.ts:309-316` · function · ×2 files · ×2 uses

```ts
export function arrowHeadPath(tip: Point, from: Point): string
```

Arrowhead at `tip`, pointing away from `from`: 10px wings spread 0.4 rad either side.

<a id="interface-bendPoint"></a>

**`bendPoint`** · `src/frontend/lib/domain/edgeRouting.ts:7` · re-export · ×2 files · ×2 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](edgeBend.ts.md#interface-bendPoint)

<a id="interface-roundedPath"></a>

**`roundedPath`** · `src/frontend/lib/domain/edgeRouting.ts:276-291` · function · ×2 files · ×3 uses

```ts
export function roundedPath(points: readonly Point[], radius: number): string
```

A polyline with each corner rounded off by up to `radius`, never more than half of either adjoining segment.

<a id="interface-CORNER_RADIUS"></a>

**`CORNER_RADIUS`** · `src/frontend/lib/domain/edgeRouting.ts:318` · constant · ×1 files · ×1 uses

```ts
export const CORNER_RADIUS
```

<a id="interface-RouteEdge"></a>

**`RouteEdge`** · `src/frontend/lib/domain/edgeRouting.ts:21-30` · interface · ×1 files · ×3 uses

```ts
export interface RouteEdge
```

<a id="interface-RouteEnds"></a>

**`RouteEnds`** · `src/frontend/lib/domain/edgeRouting.ts:116` · interface · ×1 files · ×1 uses

```ts
export interface RouteEnds
```

Two cards a route joins.

<a id="interface-RouterName"></a>

**`RouterName`** · `src/frontend/lib/domain/edgeRouting.ts:54` · type · ×1 files · ×2 uses

```ts
export type RouterName
```

"settled" routes whole diagrams, "quick" the few connections a drag moves, which must not wait behind a whole diagram.

<a id="interface-RoutingStyle"></a>

**`RoutingStyle`** · `src/frontend/lib/domain/edgeRouting.ts:32-39` · interface · ×1 files · ×3 uses

```ts
export interface RoutingStyle
```

<a id="interface-bendThrough"></a>

**`bendThrough`** · `src/frontend/lib/domain/edgeRouting.ts:7` · re-export · ×1 files · ×3 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](edgeBend.ts.md#interface-bendThrough)

<a id="interface-edgeAttachments"></a>

**`edgeAttachments`** · `src/frontend/lib/domain/edgeRouting.ts:240-273` · function · ×1 files · ×2 uses

```ts
export function edgeAttachments(cards: readonly RouteCard[], edges: ReadonlyArray<Pick<RouteEdge, "id" | "source" | "target">>): Map<string, EdgeAttachment>
```

Unrouted ends for every edge, keyed by edge id: edges sharing a card side get their own point on it. An edge with an
endpoint missing from `cards` is omitted.

<a id="interface-isClearOfCards"></a>

**`isClearOfCards`** · `src/frontend/lib/domain/edgeRouting.ts:145-154` · function · ×1 files · ×1 uses

```ts
export function isClearOfCards(route: readonly Point[], cards: readonly Rect[]): boolean
```

Whether no segment of a right-angled route runs through a card.

<a id="interface-loadRouter"></a>

**`loadRouter`** · `src/frontend/lib/domain/edgeRouting.ts:70-73` · function · ×1 files · ×1 uses

```ts
export function loadRouter(): Promise<boolean>
```

Starts the settled router ahead of its first request; resolves false if it cannot route.

<a id="interface-orthogonalRoute"></a>

**`orthogonalRoute`** · `src/frontend/lib/domain/edgeRouting.ts:324-344` · function · ×1 files · ×1 uses

```ts
export function orthogonalRoute(from: AttachPoint, to: AttachPoint, bend: number)
```

The unrouted elbow between two attach points: a Z between facing sides, whose middle lane `bend` shifts, else an L.
`axis` is the way that lane slides, null for a route without one.

<a id="interface-requestRoutes"></a>

**`requestRoutes`** · `src/frontend/lib/domain/edgeRouting.ts:61-65` · function · ×1 files · ×1 uses

```ts
export function requestRoutes(name: RouterName, input: RouteInput): Promise<Routes | null>
```

Routes in the background, in the order asked; null when routing is unavailable or failed.

<a id="interface-steppedRoute"></a>

**`steppedRoute`** · `src/frontend/lib/domain/edgeRouting.ts:188-204` · function · ×1 files · ×1 uses

```ts
export function steppedRoute(source: Rect, target: Rect, cards: readonly Rect[]): Point[]
```

A right-angled route from the right side of `source` to the left side of `target` that steps past the cards in between.

Routes to one target share their last turn and stretch. `cards` are all of the diagram's, `source` and `target` among them.

<a id="interface-stretchedRoute"></a>

**`stretchedRoute`** · `src/frontend/lib/domain/edgeRouting.ts:119-142` · function · ×1 files · ×1 uses

```ts
export function stretchedRoute(route: Point[], before: RouteEnds, after: RouteEnds): Point[]
```

A right-angled route after its cards moved: still attached and right-angled, but ignoring cards in the way.

<a id="interface-normalOffset"></a>

**`normalOffset`** · `src/frontend/lib/domain/edgeRouting.ts:7` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](edgeBend.ts.md#interface-normalOffset)

<a id="interface-normalPoint"></a>

**`normalPoint`** · `src/frontend/lib/domain/edgeRouting.ts:7` · re-export · ×0 files · ×0 uses

Defined in [`src/frontend/lib/domain/edgeBend.ts`](edgeBend.ts.md#interface-normalPoint)
