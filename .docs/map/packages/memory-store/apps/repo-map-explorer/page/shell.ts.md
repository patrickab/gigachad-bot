# `packages/memory-store/apps/repo-map-explorer/page/shell.ts`

Script the explorer app runs in every page it shows, giving the window its zoom keys and Ctrl+wheel zoom.

The explorer page comes from a server and knows nothing of the desktop window. The app therefore adds this script to every page it loads; it restores the stored zoom and changes it on key presses.

Consumes:
- The app's commands for reading and setting the page zoom

Provides:
- The same zoom behaviour on the app's own page and on the explorer

Invariants:
- Once the app has answered with the stored zoom, zoom events are caught before the page and stopped; until then they reach the page
- It is bundled as one self-contained script to `dist/shell.js`, which the Rust build embeds

Facts:
- It runs as a WebKit user script, so the explorer's content security policy neither blocks it nor has to be loosened
- On a page that is neither the app's nor the stored server's the commands are refused and the zoom keys do nothing

## Directory

- [`packages/memory-store/apps/repo-map-explorer/page/`](../page.md)

## Imports

- [`packages/memory-store/apps/repo-map-explorer/page/zoom.ts`](zoom.ts.md)
- [`src/frontend/lib/wheelGestures.ts`](../../../../../src/frontend/lib/wheelGestures.ts.md)
