# `packages/memory-store/ts/repo_map/visualize/client/canvas.ts`

The explorer's centre canvas: draws the repository as zoomable nested circles with imports, legend and focus mode.

It gives the reader a picture of the whole repository: directories open into their content while zooming in, and lines show which parts import which. Clicking a circle selects it for the whole page, and a selection made elsewhere moves the view to it. Focus mode shows only the selection's imports and importers up to a chosen number of hops.

Consumes:
- Events and graph of the explorer store: a new repository forgets the layout, a selection moves the camera unless it came from the canvas, a theme change re-reads the colours
- Layout, folding, neighbourhood and label calculations from canvas-lib.ts
- Theme colours from CSS custom properties on the body and on its own region

Provides:
- Selection by click, clearing by a click on empty canvas
- A state filter (the legend), an imports switch, fit (button or F) and focus mode

Invariants:
- Draws on demand only, at most one requested frame at a time; every change of what is shown must request a frame
- A directory opens at a fixed drawn size, so the open set only grows with zoom and its count identifies it; folding reruns only when that count changes
- A directory's imports never resolve to its content before the directory itself opens
- Only what the current highlight draws can be hit, so nodes hidden by focus mode are not clickable
- The layout does not change in focus mode; leaving it brings the whole map back as it was

State:
- Module-level variables hold layout, camera, folded view, highlight, filter and focus mode: one canvas per page, nothing persists
- Filter, imports switch and focus mode survive a repository change; layout and camera do not

Facts:
- No dashed lines or rings: SwiftShader rasterises them so slowly that a hub's neighbourhood took 50-100 ms a frame, hence open versus filled arrowheads
- A custom renderer replaces force-graph, which missed 60 fps at about 6,300 nodes and gave no stable layout
- Edges per frame are capped (heaviest first, highlighted ones nearest hops first), so not every import is visible at once
- Wide lines are stroked one by one on purpose: one wide translucent path of many crossing lines costs several times as much
- A filtered-out directory stays drawn while it holds shown files
- While the region has no size, fitting and first placement are postponed until it gets one
- Wheel with Ctrl is left to the browser's page zoom

## Directory

- [`packages/memory-store/ts/repo_map/visualize/client/`](../client.md)

## Imports

- [`packages/memory-store/ts/repo_map/index.ts`](../../index.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client-lib.ts`](../client-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/app.ts`](app.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts`](canvas-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/dom.ts`](dom.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/visualize/client.ts`](../client.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`mountCanvas`](#interface-mountCanvas) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/canvas.ts:229-260` |

<a id="interface-mountCanvas"></a>

**`mountCanvas`** · `packages/memory-store/ts/repo_map/visualize/client/canvas.ts:229-260` · function · ×1 files · ×1 uses

```ts
export function mountCanvas(canvasRegion: HTMLElement, explorerApp: ExplorerApp): void
```
