# `packages/memory-store/ts/repo_map/visualize/client/palette.css`

Styles the explorer's search overlay: backdrop, card, search field, result rows and status line.

Consumes:
- Theme tokens of the page's shared stylesheet and the `--state-color` that state classes set
- Class names from the markup of palette.ts and palette-lib.ts

Invariants:
- The overlay is laid out only while not `hidden`: an unconditional `display` would show the closed palette

Facts:
- A long path truncates its directory part first, so the name stays readable

## Directory

- [`packages/memory-store/ts/repo_map/visualize/client/`](../client.md)
