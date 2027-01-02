# `src/frontend/components/diagram`

Shared parts of the app's diagrams: the React Flow canvas, cards and connections, and a frame for drawn pictures.

A diagram feature brings its own content; what every such diagram needs beneath that lives here. The feature turns its cards into React Flow nodes with `nestedNodes.ts` and draws each in the frame of `DiagramCard.tsx`, which holds the border, fill, selection and focus look. An editable diagram merges each rebuilt list into the live one, so selection and measurements survive; a read-only one passes it through `useUnchangedItems.ts`, so only cards and connections with new content render again.

`DiagramSurface.tsx` shows the nodes on a canvas to pan and zoom, for viewing or for editing; an editable one is usable without any card. `useSurfaceCamera.ts` frames the first view and moves it afterwards, in an editable diagram also to a card that gets the keyboard focus out of sight, and `useDiagramDetail.ts` tells a card how much is readable at the zoom on the screen. `useConnectionRoutes.ts` answers where each connection runs: an editable diagram hands over its live nodes, a read-only one with known card sizes hands over its cards and has them routed frame by frame, left to right, with connections to one card ending in a shared trunk. `DiagramLine.tsx` draws a connection along the answered points inside the feature's own edge type. `DiagramDetails.tsx` lays a diagram out with the details of the selected item, beside it or in a sheet below it by the room there is, and closes them on Escape before anything around the diagram sees the key.

Apart from these, `PictureFrame.tsx` frames a mermaid diagram or mind map that is already drawn as a picture, so it can be panned, zoomed, copied and saved. A host that wants such a picture to fill its box instead of keeping its own height wraps its content in `PictureHost.tsx`.

## Boundaries

- Knows nothing of a diagram's content, such as architecture kinds or factory plans: it depends on shared components, hooks and `src/frontend/lib`, not on features
- Nodes must be listed with parents before their children, as `nestedNodes.ts` returns them; the routing of dragged frames relies on that order
- A feature loads its diagram through a lazy module: a static import of the canvas pulls React Flow into the importer's bundle

## Where to change

- Change when connections are rerouted, or how they stay inside a frame: `src/frontend/components/diagram/useConnectionRoutes.ts`
- Fix selection or a drag being lost when a diagram is rebuilt: `src/frontend/components/diagram/nestedNodes.ts`
- Fix cards of a read-only diagram rendering again although nothing in them changed: `src/frontend/components/diagram/useUnchangedItems.ts`
- Change the zoom range, the first view, or what wheel, pinch, keys and focus do to the view: `src/frontend/components/diagram/useSurfaceCamera.ts`
- Change from which zoom on cards show less, or how much thicker lines and borders get then: `src/frontend/components/diagram/DiagramSurface.css`, `src/frontend/components/diagram/useDiagramDetail.ts`
- Change from which width on the details sit beside the diagram, or how they close: `src/frontend/components/diagram/DiagramDetails.tsx`

## Parent

- [`src/frontend/components/`](../components.md)

## Contents

| Name                                                          | Description |
| ------------------------------------------------------------- | --- |
| [`DiagramCard.css`](diagram/DiagramCard.css.md)               | Selection, highlight and keyboard focus styles of a diagram card. |
| [`DiagramCard.tsx`](diagram/DiagramCard.tsx.md)               | The box of one card in a diagram: border, fill, header for frames, selection and highlighting. |
| [`DiagramDetails.tsx`](diagram/DiagramDetails.tsx.md)         | Shows a diagram with a details panel for the selection, beside it when wide and as a bottom sheet when narrow. |
| [`DiagramLine.css`](diagram/DiagramLine.css.md)               | Styles diagram connections: widths, halo, dashes, travelling dots and the pressable area. |
| [`DiagramLine.tsx`](diagram/DiagramLine.tsx.md)               | Draws one diagram connection along given points with arrow and label, for use in a React Flow edge. |
| [`DiagramShapes.tsx`](diagram/DiagramShapes.tsx.md)           | The SVG drawing of diagram shapes and connections, in canvas units, for the canvas and the phone's viewer. |
| [`DiagramSurface.css`](diagram/DiagramSurface.css.md)         | Maps React Flow's colours to the app's theme and thickens strokes when zoomed out. |
| [`DiagramSurface.tsx`](diagram/DiagramSurface.tsx.md)         | The pan-and-zoom canvas every diagram is drawn on, for viewing or editing. |
| [`PictureFrame.css`](diagram/PictureFrame.css.md)             | Styles the frame of a drawn diagram that can be panned and zoomed within a text. |
| [`PictureFrame.tsx`](diagram/PictureFrame.tsx.md)             | Frames a drawn mermaid diagram or mind map so it can be panned, zoomed, copied and saved. |
| [`PictureHost.tsx`](diagram/PictureHost.tsx.md)               | Box that decides whether a drawn diagram inside keeps its own height or fills the box. |
| [`nestedNodes.ts`](diagram/nestedNodes.ts.md)                 | Converts a diagram's nested cards between absolute positions and the parent-relative ones React Flow needs. |
| [`useConnectionRoutes.ts`](diagram/useConnectionRoutes.ts.md) | Decides when a diagram's connections are routed around its cards, and what is drawn until the routes arrive |
| [`useDiagramDetail.ts`](diagram/useDiagramDetail.ts.md)       | Defines how much a diagram card shows at the current zoom: full, compact or minimal. |
| [`useSurfaceCamera.ts`](diagram/useSurfaceCamera.ts.md)       | The camera of every diagram surface: first view, zoom, pan, and holding or revealing a card. |
| [`useUnchangedItems.ts`](diagram/useUnchangedItems.ts.md)     | Keeps unchanged diagram cards and connections as the same objects so React Flow does not redraw them. |

## Imports from

- [`src/frontend/components/content/`](content.md)
- [`src/frontend/components/ui/`](ui.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
- [`src/frontend/lib/settings/`](../lib/settings.md)
- [`src/frontend/packages/chat-ui/src/`](../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/components/content/markdown/`](content/markdown.md)
- [`src/frontend/features/editor/`](../features/editor.md)
- [`src/frontend/features/editor/architecture/`](../features/editor/architecture.md)
- [`src/frontend/features/editor/canvas/`](../features/editor/canvas.md)
- [`src/frontend/features/editor/canvas/attachments/`](../features/editor/canvas/attachments.md)
- [`src/frontend/features/editor/canvas/camera/`](../features/editor/canvas/camera.md)
- [`src/frontend/features/editor/canvas/diagram/`](../features/editor/canvas/diagram.md)
- [`src/frontend/features/factory/panel/`](../features/factory/panel.md)
- [`src/frontend/features/factory/panel/planGraph/`](../features/factory/panel/planGraph.md)
- [`src/frontend/features/mobile/canvas/`](../features/mobile/canvas.md)
- [`src/frontend/features/settings/`](../features/settings.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useUnchangedValue`](diagram/useUnchangedItems.ts.md#interface-useUnchangedValue) | function | ×4 | ×6 | The value given in the render before while its content is the same, else the new one. Memoize `value`: each new object… | `src/frontend/components/diagram/useUnchangedItems.ts:54-57` |
| [`PictureHost`](diagram/PictureHost.tsx.md#interface-PictureHost) | function | ×3 | ×6 | A `div` that a drawn diagram inside it fills while `isFilled`; the box needs a height of its own then. | `src/frontend/components/diagram/PictureHost.tsx:18-24` |
| [`useDiagramDetail`](diagram/useDiagramDetail.ts.md#interface-useDiagramDetail) | constant | ×3 | ×3 | The detail level of the surrounding `DiagramSurface`, `full` outside of one. | `src/frontend/components/diagram/useDiagramDetail.ts:23` |
| [`ConnectionDrawing`](diagram/DiagramShapes.tsx.md#interface-ConnectionDrawing) | constant | ×2 | ×2 |  | `src/frontend/components/diagram/DiagramShapes.tsx:74-106` |
| [`DiagramCard`](diagram/DiagramCard.tsx.md#interface-DiagramCard) | function | ×2 | ×4 |  | `src/frontend/components/diagram/DiagramCard.tsx:36-55` |
| [`DiagramLine`](diagram/DiagramLine.tsx.md#interface-DiagramLine) | function | ×2 | ×3 |  | `src/frontend/components/diagram/DiagramLine.tsx:58-97` |
| [`DiagramSurface`](diagram/DiagramSurface.tsx.md#interface-DiagramSurface) | function | ×2 | ×3 | A diagram on a canvas to pan and zoom; fills its parent's box. | `src/frontend/components/diagram/DiagramSurface.tsx:65-131` |
| [`DiagramSurfaceHandle`](diagram/DiagramSurface.tsx.md#interface-DiagramSurfaceHandle) | interface | ×2 | ×2 |  | `src/frontend/components/diagram/DiagramSurface.tsx:21-34` |
| [`ShapeDrawing`](diagram/DiagramShapes.tsx.md#interface-ShapeDrawing) | constant | ×2 | ×3 |  | `src/frontend/components/diagram/DiagramShapes.tsx:48-72` |
| [`diagramColor`](diagram/DiagramShapes.tsx.md#interface-diagramColor) | constant | ×2 | ×2 |  | `src/frontend/components/diagram/DiagramShapes.tsx:11` |
| [`nestCards`](diagram/nestedNodes.ts.md#interface-nestCards) | function | ×2 | ×2 | React Flow nodes for the cards, parents before their children; `contentOf` gives the rest, such as `type` and `data`. | `src/frontend/components/diagram/nestedNodes.ts:30-47` |
| [`useConnectionLines`](diagram/DiagramShapes.tsx.md#interface-useConnectionLines) | function | ×2 | ×2 |  | `src/frontend/components/diagram/DiagramShapes.tsx:25-30` |
| [`useDiagramTextMeasure`](diagram/DiagramShapes.tsx.md#interface-useDiagramTextMeasure) | function | ×2 | ×2 | Measures text in the look's font, anew once the fonts have loaded. | `src/frontend/components/diagram/DiagramShapes.tsx:14-23` |
| [`DiagramConnection`](diagram/useConnectionRoutes.ts.md#interface-DiagramConnection) | interface | ×1 | ×3 |  | `src/frontend/components/diagram/useConnectionRoutes.ts:11-17` |
| [`DiagramDetail`](diagram/useDiagramDetail.ts.md#interface-DiagramDetail) | type | ×1 | ×3 | - `full`: text at its normal size is readable | `src/frontend/components/diagram/useDiagramDetail.ts:9` |
| [`DiagramDetails`](diagram/DiagramDetails.tsx.md#interface-DiagramDetails) | function | ×1 | ×2 | Lays a diagram out with the details of what is selected; fills its parent's box. | `src/frontend/components/diagram/DiagramDetails.tsx:72-118` |
| [`DrawnPaths`](diagram/DiagramShapes.tsx.md#interface-DrawnPaths) | function | ×1 | ×1 |  | `src/frontend/components/diagram/DiagramShapes.tsx:32-46` |
| [`FALLBACK_SIZE`](diagram/nestedNodes.ts.md#interface-FALLBACK_SIZE) | constant | ×1 | ×1 | The size of a card not measured yet. | `src/frontend/components/diagram/nestedNodes.ts:7` |
| [`MAX_ZOOM`](diagram/useSurfaceCamera.ts.md#interface-MAX_ZOOM) | constant | ×1 | ×1 |  | `src/frontend/components/diagram/useSurfaceCamera.ts:15` |
| [`MIN_ZOOM`](diagram/useSurfaceCamera.ts.md#interface-MIN_ZOOM) | constant | ×1 | ×1 | The zoom range at a host scale of 1. | `src/frontend/components/diagram/useSurfaceCamera.ts:14` |
| [`NestableCard`](diagram/nestedNodes.ts.md#interface-NestableCard) | interface | ×1 | ×2 |  | `src/frontend/components/diagram/nestedNodes.ts:9-17` |
| [`PictureFrame`](diagram/PictureFrame.tsx.md#interface-PictureFrame) | function | ×1 | ×2 |  | `src/frontend/components/diagram/PictureFrame.tsx:51-249` |
| [`clampZoom`](diagram/useSurfaceCamera.ts.md#interface-clampZoom) | constant | ×1 | ×1 |  | `src/frontend/components/diagram/useSurfaceCamera.ts:60` |
| [`flowCamera`](diagram/useSurfaceCamera.ts.md#interface-flowCamera) | function | ×1 | ×1 | React Flow's view as the shared camera hooks read and move it; only to be called once there is a `flow`. | `src/frontend/components/diagram/useSurfaceCamera.ts:63-71` |
| [`reconcile`](diagram/nestedNodes.ts.md#interface-reconcile) | function | ×1 | ×2 | The `next` items with the selection, measurements and drags of the `current` ones; an item being dragged stays as it is. | `src/frontend/components/diagram/nestedNodes.ts:75-86` |
| [`useConnectionRoutes`](diagram/useConnectionRoutes.ts.md#interface-useConnectionRoutes) | function | ×1 | ×1 | Where the connections between the live flow nodes run; `nodes` has parents before their children. Until a new route… | `src/frontend/components/diagram/useConnectionRoutes.ts:208-232` |
| [`useFrameRoutes`](diagram/useConnectionRoutes.ts.md#interface-useFrameRoutes) | function | ×1 | ×1 | Routes for connections from left to right between cards of the same frame, by connection id in absolute coordinates. | `src/frontend/components/diagram/useConnectionRoutes.ts:301-334` |
| [`useUnchangedItems`](diagram/useUnchangedItems.ts.md#interface-useUnchangedItems) | function | ×1 | ×2 | The given items, as the objects of the render before where their content is the same; so too the list and the parts of… | `src/frontend/components/diagram/useUnchangedItems.ts:60-63` |

**`useUnchangedValue`** · `src/frontend/components/diagram/useUnchangedItems.ts:54-57` · function · ×4 files · ×6 uses

```ts
export function useUnchangedValue<T>(value: T): T
```

The value given in the render before while its content is the same, else the new one. Memoize `value`: each new object is compared in full.

**`PictureHost`** · `src/frontend/components/diagram/PictureHost.tsx:18-24` · function · ×3 files · ×6 uses

```tsx
export function PictureHost({ isFilled, className, ...divProps }: PictureHostProps)
```

A `div` that a drawn diagram inside it fills while `isFilled`; the box needs a height of its own then.

**`useDiagramDetail`** · `src/frontend/components/diagram/useDiagramDetail.ts:23` · constant · ×3 files · ×3 uses

```ts
export const useDiagramDetail
```

The detail level of the surrounding `DiagramSurface`, `full` outside of one.

**`ConnectionDrawing`** · `src/frontend/components/diagram/DiagramShapes.tsx:74-106` · constant · ×2 files · ×2 uses

```tsx
export const ConnectionDrawing
```

**`DiagramCard`** · `src/frontend/components/diagram/DiagramCard.tsx:36-55` · function · ×2 files · ×4 uses

```tsx
export function DiagramCard({ kind, header, selected = false, emphasis = "normal", className, children, ...domProps }: DiagramCardProps)
```

**`DiagramLine`** · `src/frontend/components/diagram/DiagramLine.tsx:58-97` · function · ×2 files · ×3 uses

```tsx
export function DiagramLine({ points, shape = "elbow", emphasis = "normal", selected = false, pattern = "solid", isActive = false, color, arrow = true, label, labelAbove, isLabelEdited = false, children }: DiagramLineProps)
```

**`DiagramSurface`** · `src/frontend/components/diagram/DiagramSurface.tsx:65-131` · function · ×2 files · ×3 uses

```tsx
export function DiagramSurface<FlowNode extends Node, FlowEdge extends Edge>({
  nodes, edges, mode, framing, autoFit = false, hostScale, label, toolbar, children, ref, onNodesChange, ...flowProps
}: DiagramSurfaceProps<FlowNode, FlowEdge>)
```

A diagram on a canvas to pan and zoom; fills its parent's box.

**`DiagramSurfaceHandle`** · `src/frontend/components/diagram/DiagramSurface.tsx:21-34` · interface · ×2 files · ×2 uses

```tsx
export interface DiagramSurfaceHandle<FlowNode extends Node = Node, FlowEdge extends Edge = Edge>
```

**`ShapeDrawing`** · `src/frontend/components/diagram/DiagramShapes.tsx:48-72` · constant · ×2 files · ×3 uses

```tsx
export const ShapeDrawing
```

**`diagramColor`** · `src/frontend/components/diagram/DiagramShapes.tsx:11` · constant · ×2 files · ×2 uses

```tsx
export const diagramColor
```

**`nestCards`** · `src/frontend/components/diagram/nestedNodes.ts:30-47` · function · ×2 files · ×2 uses

```ts
export function nestCards<Card extends NestableCard, Content extends object>(cards: readonly Card[], contentOf: (card: Card) => Content): Array<Content & NodePlacement>
```

React Flow nodes for the cards, parents before their children; `contentOf` gives the rest, such as `type` and `data`.

**`useConnectionLines`** · `src/frontend/components/diagram/DiagramShapes.tsx:25-30` · function · ×2 files · ×2 uses

```tsx
export function useConnectionLines(shapes: readonly CanvasShape[], connections: readonly CanvasConnection[]): Map<string, ConnectionLine>
```

**`useDiagramTextMeasure`** · `src/frontend/components/diagram/DiagramShapes.tsx:14-23` · function · ×2 files · ×2 uses

```tsx
export function useDiagramTextMeasure(look: DiagramLook): (text: string) => number
```

Measures text in the look's font, anew once the fonts have loaded.

**`DiagramConnection`** · `src/frontend/components/diagram/useConnectionRoutes.ts:11-17` · interface · ×1 files · ×3 uses

```ts
export interface DiagramConnection
```

**`DiagramDetail`** · `src/frontend/components/diagram/useDiagramDetail.ts:9` · type · ×1 files · ×3 uses

```ts
export type DiagramDetail
```

- `full`: text at its normal size is readable
- `compact`: only a title and one or two marks stay readable
- `minimal`: no text is readable, show a state mark or colour only

**`DiagramDetails`** · `src/frontend/components/diagram/DiagramDetails.tsx:72-118` · function · ×1 files · ×2 uses

```tsx
export function DiagramDetails({ children, details, title, actions, onClose, label }: DiagramDetailsProps): ReactElement
```

Lays a diagram out with the details of what is selected; fills its parent's box.

**`DrawnPaths`** · `src/frontend/components/diagram/DiagramShapes.tsx:32-46` · function · ×1 files · ×1 uses

```tsx
export function DrawnPaths({ paths, color }: { paths: readonly DrawnPath[]; color: DiagramColor })
```

**`FALLBACK_SIZE`** · `src/frontend/components/diagram/nestedNodes.ts:7` · constant · ×1 files · ×1 uses

```ts
export const FALLBACK_SIZE
```

The size of a card not measured yet.

**`MAX_ZOOM`** · `src/frontend/components/diagram/useSurfaceCamera.ts:15` · constant · ×1 files · ×1 uses

```ts
export const MAX_ZOOM
```

**`MIN_ZOOM`** · `src/frontend/components/diagram/useSurfaceCamera.ts:14` · constant · ×1 files · ×1 uses

```ts
export const MIN_ZOOM
```

The zoom range at a host scale of 1.

**`NestableCard`** · `src/frontend/components/diagram/nestedNodes.ts:9-17` · interface · ×1 files · ×2 uses

```ts
export interface NestableCard
```

**`PictureFrame`** · `src/frontend/components/diagram/PictureFrame.tsx:51-249` · function · ×1 files · ×2 uses

```tsx
export function PictureFrame({ source, bounds, children }: DiagramFrameProps)
```

**`clampZoom`** · `src/frontend/components/diagram/useSurfaceCamera.ts:60` · constant · ×1 files · ×1 uses

```ts
export const clampZoom
```

**`flowCamera`** · `src/frontend/components/diagram/useSurfaceCamera.ts:63-71` · function · ×1 files · ×1 uses

```ts
export function flowCamera<FlowNode extends Node, FlowEdge extends Edge>(flow: ReactFlowInstance<FlowNode, FlowEdge> | null)
```

React Flow's view as the shared camera hooks read and move it; only to be called once there is a `flow`.

**`reconcile`** · `src/frontend/components/diagram/nestedNodes.ts:75-86` · function · ×1 files · ×2 uses

```ts
export function reconcile<T extends { id: string }>(current: T[], next: T[]): T[]
```

The `next` items with the selection, measurements and drags of the `current` ones; an item being dragged stays as it is.

**`useConnectionRoutes`** · `src/frontend/components/diagram/useConnectionRoutes.ts:208-232` · function · ×1 files · ×1 uses

```ts
export function useConnectionRoutes(nodes: readonly RoutableNode[], connections: readonly DiagramConnection[]): ConnectionRoutes
```

Where the connections between the live flow nodes run; `nodes` has parents before their children.
Until a new route arrives, a connection keeps its last one, stretched after its cards.

**`useFrameRoutes`** · `src/frontend/components/diagram/useConnectionRoutes.ts:301-334` · function · ×1 files · ×1 uses

```ts
export function useFrameRoutes(cards: readonly NestableCard[], connections: readonly DiagramConnection[], framePadding: number): Routes
```

Routes for connections from left to right between cards of the same frame, by connection id in absolute coordinates.

- Connections to one card end in a shared trunk
- Until a route arrives, a connection steps around the cards
- `framePadding`: the free space above and below a frame's contents, which its routes may use but not leave

**`useUnchangedItems`** · `src/frontend/components/diagram/useUnchangedItems.ts:60-63` · function · ×1 files · ×2 uses

```ts
export function useUnchangedItems<T extends Item>(items: T[]): T[]
```

The given items, as the objects of the render before where their content is the same; so too the list and the parts of a changed item.
