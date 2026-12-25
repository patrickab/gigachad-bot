# `src/frontend/components/diagram/useSurfaceCamera.ts`

The camera of every diagram surface: first view, zoom, pan, and holding or revealing a card.

React Flow, the library that draws the diagrams, keeps the current view and pans by drag; every other move is made here. The shared diagram surface uses it and passes some of its moves on to the feature, for example to keep an opened card where it was pressed.

Consumes:
- Nodes with parents before their children and their size in `style`, as `nestCards` makes them; the measured size counts only without one
- The host's scale, given only when the diagram sits inside a canvas that zooms
- Whether the surface shows its canvas without a card, as an editable diagram does
- React Flow's class names of cards, viewport and label layer, to tell what got the focus

Provides:
- A first view computed before React Flow mounts; for a diagram that has cards by then, its first frame shows them
- The first cards that reach a canvas shown empty are framed, unless the user pressed or moved it before: a card drawn there stays under the pen
- Wheel and pinch zoom that keep the point under the pointer, two-finger pan, and keys while the surface itself has the focus
- In an editable diagram, a card that gets the keyboard focus, and a connection's label input that gets any focus, is brought into view
- Revealing a card, or on request only its top left corner of a given size
- The diagrams' zoom range at a host scale of 1

Invariants:
- After the first cards were framed, new nodes alone never move the camera, except in a `fit` view that is still settling
- The effect that applies a hold must stay an effect, not a layout effect: React Flow takes over new nodes in an effect too, and both have to show in the same frame
- A resized box keeps its centre only when `hostScale` is given; elsewhere the camera stays
- A reveal glides with `interpolate: "linear"`: React Flow's default glide changes the zoom on the way, and a second reveal in the middle of it would keep that zoom

State:
- Whether the first cards still wait to be framed, in a ref: until they are, or until the user or a hold takes the camera
- Whether the first `fit` view still settles, in a ref: until 120 ms after the last card was measured, or until the user, a hold or a reveal takes the camera
- The pending hold: the card and where it was before the change; it waits until nodes arrive

Facts:
- React Flow's own pan to a focused card must stay off: it takes a nested card's position within its parent for one in the diagram
- A label input is measured against React Flow's viewport element, not the box: the browser scrolls to a focused input before React Flow undoes it, which moves both alike
- A text field inside a card does not move the camera, since a press can focus it and the card would leave the pointer
- The app's tab manager takes the Tab key outside text fields to switch tabs, so there Tab does not reach the cards
- An empty first render does not mean an empty diagram: the architecture editor fills its nodes in a layout effect
- Fitting without a card does nothing and leaves the camera free, else an `autoFit` on an empty canvas would keep the first cards from being framed
- Browsers do not name the wheel's device: a gesture is a mouse's when its first event comes in lines, or without a horizontal part and with a `wheelDelta` in multiples of 120; events within 200 ms belong to the same gesture
- A free-spinning mouse wheel with fine steps therefore pans; ctrl+wheel zooms on every device
- Wheel events sent through Chrome's debugging protocol always look like mouse notches, so a browser test cannot show a trackpad pan that way
- The wheel listener is a native one, since React's are passive and could not keep the page from zooming
- A list inside a card scrolls itself only when it sits in React Flow's `nowheel` class and has more to scroll

## Directory

- [`src/frontend/components/diagram/`](../diagram.md)

## Imports

- [`src/frontend/hooks/useTwoFingerGesture.ts`](../../hooks/useTwoFingerGesture.ts.md)
- [`src/frontend/hooks/useViewportReframe.ts`](../../hooks/useViewportReframe.ts.md)

## Imported by

- [`src/frontend/features/editor/architecture/ArchitectureDiagramSurface.tsx`](../../features/editor/architecture/ArchitectureDiagramSurface.tsx.md)
- [`src/frontend/features/pi/planGraph/PlanGraphSurface.tsx`](../../features/pi/planGraph/PlanGraphSurface.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MAX_ZOOM`](#interface-MAX_ZOOM) | constant | ×2 | ×2 |  | `src/frontend/components/diagram/useSurfaceCamera.ts:11` |
| [`MIN_ZOOM`](#interface-MIN_ZOOM) | constant | ×2 | ×2 | The zoom range at a host scale of 1; ReactFlow's minZoom and maxZoom are these times `hostScale`. | `src/frontend/components/diagram/useSurfaceCamera.ts:10` |
| [`useSurfaceCamera`](#interface-useSurfaceCamera) | function | ×1 | ×1 | The surface's camera: fitting, wheel and pinch zoom, and keeping the view steady while the frame resizes or the host… | `src/frontend/components/diagram/useSurfaceCamera.ts:18-78` |

<a id="interface-MAX_ZOOM"></a>

**`MAX_ZOOM`** · `src/frontend/components/diagram/useSurfaceCamera.ts:11` · constant · ×2 files · ×2 uses

```ts
export const MAX_ZOOM
```

<a id="interface-MIN_ZOOM"></a>

**`MIN_ZOOM`** · `src/frontend/components/diagram/useSurfaceCamera.ts:10` · constant · ×2 files · ×2 uses

```ts
export const MIN_ZOOM
```

The zoom range at a host scale of 1; ReactFlow's minZoom and maxZoom are these times `hostScale`.

<a id="interface-useSurfaceCamera"></a>

**`useSurfaceCamera`** · `src/frontend/components/diagram/useSurfaceCamera.ts:18-78` · function · ×1 files · ×1 uses

```ts
export function useSurfaceCamera<FlowNode extends Node, FlowEdge extends Edge>({ flow, viewportRef, onNodesChange, autoFit, hostScale, readOnly }: {
  flow: ReactFlowInstance<FlowNode, FlowEdge> | null
  viewportRef: RefObject<HTMLDivElement | null>
  onNodesChange: (changes: NodeChange<FlowNode>[]) => void
  autoFit: boolean
  hostScale: number
  readOnly: boolean
})
```

The surface's camera: fitting, wheel and pinch zoom, and keeping the view
steady while the frame resizes or the host canvas zooms. Read-only leaves the
pinch to React Flow (`zoomOnPinch`).
