# `src/frontend/components/diagram/useSurfaceCamera.ts`

The camera of every diagram surface: first view, zoom, pan, and holding or revealing a card.

React Flow, the library that draws the diagrams, keeps the current view and pans by drag; every other move is made here. The shared diagram surface uses it and passes some of its moves on to the feature.

Consumes:
- Nodes with parents before their children and their size in `style`, as `nestCards` makes them
- The host's scale, given only when the diagram sits inside a canvas that zooms
- The shared wheel, two-finger and viewport-reframe hooks

Provides:
- A first view computed before React Flow mounts
- Holding a card at its screen spot across a change, revealing a card, fitting all
- Running a camera move after the view has followed a resize of its box, with a cancel; nothing runs without a box
- A card that gets keyboard focus, and a connection's label input that gets focus, is brought into view

Invariants:
- After the first cards were framed, new nodes alone never move the camera, except in a `fit` view that is still settling
- The effect that applies a hold must stay an effect, not a layout effect: React Flow takes over new nodes in an effect too
- A reveal glides with `interpolate: "linear"`, else a second reveal mid-glide keeps a changed zoom

State:
- Whether the first cards still wait to be framed and whether the first `fit` view still settles, in refs
- The pending hold waits until nodes arrive

Facts:
- The `fit` view counts as settled once no card was measured for a fixed time, then it is framed again
- When `autoFit` turns true the graph is fitted at once and again on each resize of the box, until the size rests for that same time
- A text field inside a card does not move the camera, since a press can focus it
- Fitting without a card does nothing and leaves the camera free

## Directory

- [`src/frontend/components/diagram/`](../diagram.md)

## Imports

- [`src/frontend/components/diagram/nestedNodes.ts`](nestedNodes.ts.md)
- [`src/frontend/hooks/useElementSize.ts`](../../hooks/useElementSize.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useTwoFingerGesture.ts`](../../hooks/useTwoFingerGesture.ts.md)
- [`src/frontend/hooks/useViewportReframe.ts`](../../hooks/useViewportReframe.ts.md)
- [`src/frontend/hooks/useWheelGestures.ts`](../../hooks/useWheelGestures.ts.md)
- [`src/frontend/lib/domain/edgeRouting.ts`](../../lib/domain/edgeRouting.ts.md)
- [`src/frontend/lib/domain/viewport.ts`](../../lib/domain/viewport.ts.md)
- [`src/frontend/lib/findInPage.ts`](../../lib/findInPage.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/components/diagram/DiagramSurface.tsx`](DiagramSurface.tsx.md)
- [`src/frontend/features/settings/NetworkMap.tsx`](../../features/settings/NetworkMap.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`MAX_ZOOM`](#interface-MAX_ZOOM) | constant | ×2 | ×3 |  | `src/frontend/components/diagram/useSurfaceCamera.ts:18` |
| [`MIN_ZOOM`](#interface-MIN_ZOOM) | constant | ×2 | ×3 | The zoom range at a host scale of 1. | `src/frontend/components/diagram/useSurfaceCamera.ts:17` |
| [`DiagramFraming`](#interface-DiagramFraming) | type | ×1 | ×1 | `fit` shows the whole graph; `readable-start` its top left, at a zoom that keeps cards readable. | `src/frontend/components/diagram/useSurfaceCamera.ts:31` |
| [`useSurfaceCamera`](#interface-useSurfaceCamera) | function | ×1 | ×1 | Frames the graph once its box has a size and there is a card, then moves only as asked. | `src/frontend/components/diagram/useSurfaceCamera.ts:87-319` |
| [`zoomedAt`](#interface-zoomedAt) | function | ×1 | ×1 | The viewport at another zoom that keeps what lies at `anchor`, a point of the box, in place. | `src/frontend/components/diagram/useSurfaceCamera.ts:64-67` |

<a id="interface-MAX_ZOOM"></a>

**`MAX_ZOOM`** · `src/frontend/components/diagram/useSurfaceCamera.ts:18` · constant · ×2 files · ×3 uses

```ts
export const MAX_ZOOM
```

<a id="interface-MIN_ZOOM"></a>

**`MIN_ZOOM`** · `src/frontend/components/diagram/useSurfaceCamera.ts:17` · constant · ×2 files · ×3 uses

```ts
export const MIN_ZOOM
```

The zoom range at a host scale of 1.

<a id="interface-DiagramFraming"></a>

**`DiagramFraming`** · `src/frontend/components/diagram/useSurfaceCamera.ts:31` · type · ×1 files · ×1 uses

```ts
export type DiagramFraming
```

`fit` shows the whole graph; `readable-start` its top left, at a zoom that keeps cards readable.

<a id="interface-useSurfaceCamera"></a>

**`useSurfaceCamera`** · `src/frontend/components/diagram/useSurfaceCamera.ts:87-319` · function · ×1 files · ×1 uses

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

<a id="interface-zoomedAt"></a>

**`zoomedAt`** · `src/frontend/components/diagram/useSurfaceCamera.ts:64-67` · function · ×1 files · ×1 uses

```ts
export function zoomedAt(viewport: Viewport, zoom: number, anchor: Point): Viewport
```

The viewport at another zoom that keeps what lies at `anchor`, a point of the box, in place.
