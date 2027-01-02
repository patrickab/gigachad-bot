# `src/frontend/components/diagram/useSurfaceCamera.ts`

The camera of every diagram surface: first view, zoom, pan, and holding or revealing a card.

React Flow, the library that draws the diagrams, keeps the current view and pans by drag. Wheel, two-finger and find-in-page moves come from the camera gesture hook shared with the app's other surfaces, which this file connects to React Flow; the remaining moves are made here. The shared diagram surface uses it and passes some of its moves on to the feature.

Consumes:
- Nodes with parents before their children and their size in `style`, as `nestCards` makes them
- The host's scale, given only when the diagram sits inside a canvas that zooms
- The shared camera gesture and viewport-reframe hooks

Provides:
- A first view computed before React Flow mounts
- Holding a card at its screen spot across a change, revealing a card, fitting all
- Running a camera move after the view has followed a resize of its box, with a cancel; nothing runs without a box
- A card that gets keyboard focus, and a connection's label input that gets focus, is brought into view
- The zoom clamp and the adapter from React Flow's view to the shared camera hooks, which the machines network map uses too

Invariants:
- After the first cards were framed, new nodes alone never move the camera, except in a `fit` view that is still settling
- The effect that applies a hold must stay an effect, not a layout effect: React Flow takes over new nodes in an effect too
- A reveal glides with `interpolate: "linear"`, else a second reveal mid-glide keeps a changed zoom
- A move that is not a gesture's must stop a gliding zoom first (`takeCamera`), else the glide pulls the view away again

State:
- Whether the first cards still wait to be framed and whether the first `fit` view still settles, in refs
- The pending hold waits until nodes arrive

Facts:
- The `fit` view counts as settled once no card was measured for a fixed time, then it is framed again
- When `autoFit` turns true the graph is fitted at once and again on each resize of the box, until the size rests for that same time
- A text field inside a card does not move the camera, since a press can focus it
- Fitting without a card does nothing and leaves the camera free
- A resize that keeps the view's centre rescales a zoom still gliding, so its target follows the new host scale

## Directory

- [`src/frontend/components/diagram/`](../diagram.md)

## Imports

- [`src/frontend/components/diagram/nestedNodes.ts`](nestedNodes.ts.md)
- [`src/frontend/hooks/useCameraGestures.ts`](../../hooks/useCameraGestures.ts.md)
- [`src/frontend/hooks/useElementSize.ts`](../../hooks/useElementSize.ts.md)
- [`src/frontend/hooks/useViewportReframe.ts`](../../hooks/useViewportReframe.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/domain/viewport.ts`](../../lib/domain/viewport.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/diagram/DiagramSurface.tsx`](DiagramSurface.tsx.md)
- [`src/frontend/features/settings/NetworkMap.tsx`](../../features/settings/NetworkMap.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MAX_ZOOM`](#interface-MAX_ZOOM) | constant | ×2 | ×2 |  | `src/frontend/components/diagram/useSurfaceCamera.ts:15` |
| [`MIN_ZOOM`](#interface-MIN_ZOOM) | constant | ×2 | ×2 | The zoom range at a host scale of 1. | `src/frontend/components/diagram/useSurfaceCamera.ts:14` |
| [`DiagramFraming`](#interface-DiagramFraming) | type | ×1 | ×1 | `fit` shows the whole graph; `readable-start` its top left, at a zoom that keeps cards readable. | `src/frontend/components/diagram/useSurfaceCamera.ts:28` |
| [`clampZoom`](#interface-clampZoom) | constant | ×1 | ×1 |  | `src/frontend/components/diagram/useSurfaceCamera.ts:60` |
| [`flowCamera`](#interface-flowCamera) | function | ×1 | ×1 | React Flow's view as the shared camera hooks read and move it; only to be called once there is a `flow`. | `src/frontend/components/diagram/useSurfaceCamera.ts:63-71` |
| [`useSurfaceCamera`](#interface-useSurfaceCamera) | function | ×1 | ×1 | Frames the graph once its box has a size and there is a card, then moves only as asked. | `src/frontend/components/diagram/useSurfaceCamera.ts:91-313` |

<a id="interface-MAX_ZOOM"></a>

**`MAX_ZOOM`** · `src/frontend/components/diagram/useSurfaceCamera.ts:15` · constant · ×2 files · ×2 uses

```ts
export const MAX_ZOOM
```

<a id="interface-MIN_ZOOM"></a>

**`MIN_ZOOM`** · `src/frontend/components/diagram/useSurfaceCamera.ts:14` · constant · ×2 files · ×2 uses

```ts
export const MIN_ZOOM
```

The zoom range at a host scale of 1.

<a id="interface-DiagramFraming"></a>

**`DiagramFraming`** · `src/frontend/components/diagram/useSurfaceCamera.ts:28` · type · ×1 files · ×1 uses

```ts
export type DiagramFraming
```

`fit` shows the whole graph; `readable-start` its top left, at a zoom that keeps cards readable.

<a id="interface-clampZoom"></a>

**`clampZoom`** · `src/frontend/components/diagram/useSurfaceCamera.ts:60` · constant · ×1 files · ×1 uses

```ts
export const clampZoom
```

<a id="interface-flowCamera"></a>

**`flowCamera`** · `src/frontend/components/diagram/useSurfaceCamera.ts:63-71` · function · ×1 files · ×1 uses

```ts
export function flowCamera<FlowNode extends Node, FlowEdge extends Edge>(flow: ReactFlowInstance<FlowNode, FlowEdge> | null)
```

React Flow's view as the shared camera hooks read and move it; only to be called once there is a `flow`.

<a id="interface-useSurfaceCamera"></a>

**`useSurfaceCamera`** · `src/frontend/components/diagram/useSurfaceCamera.ts:91-313` · function · ×1 files · ×1 uses

```ts
export function useSurfaceCamera<FlowNode extends Node, FlowEdge extends Edge>({ boxRef, nodes, showsEmpty, framing, autoFit, hostScale: givenHostScale }: {
  boxRef: RefObject<HTMLDivElement | null>
  nodes: readonly FlowNode[]
  showsEmpty: boolean
  framing: DiagramFraming
  autoFit: boolean
  hostScale: number | undefined
})
```

Frames the graph once its box has a size and there is a card, then moves only as asked.

- `firstViewport` is null until React Flow can mount with it: once the box has a size and, unless `showsEmpty`, a card
- `hostScale` is only given for a diagram embedded in a canvas, and keeps the view's centre through a resize
- `autoFit` shows the whole graph each time it turns true
