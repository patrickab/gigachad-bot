# `packages/memory-store/ts/repo_map/visualize/client/canvas.css`

Styles the explorer's canvas area: drawing surface, fit/imports/focus controls, legend and hint.

Consumes:
- Theme tokens of the page's shared stylesheet and the `--state-color` that state classes set
- Class names from the markup canvas.ts builds

Provides:
- The two selection colours (what the selection imports, what imports it) for both themes, used by the legend and read by canvas.ts for drawing

Invariants:
- The `--canvas-selection-*` colours stay plain colour literals: canvas.ts reads the raw property value and hands it to the 2D context

Facts:
- The overlay ignores pointer events and only the legend takes them back, so the map can be dragged beside it
- canvas.ts measures the controls' and overlay's positions to frame focus mode, so moving them changes that framing

## Directory

- [`packages/memory-store/ts/repo_map/visualize/client/`](../client.md)
