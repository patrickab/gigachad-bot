# `ts/visualize/client.ts`

Browser code of the viewer: start page, force-directed graph, filters, reader and live reload.
Entry: Browser bundle entry of the viewer page

The entry of the client bundle. It wires client-lib.ts to the DOM and the canvas, fetches graphs from the server or reads the static copy's document, and re-fetches a served graph in a loop while it is shown.

Consumes:
- ts/visualize/client-lib.ts and types.ts
- Globals ForceGraph, marked, DOMPurify from the vendored classic scripts
- `window.REPO_MAP_STATIC` for a static copy, else /api/repositories and /api/graph

Provides:
- Nothing exported; runs on load

Invariants:
- The view follows location.hash; each view change bumps a generation and every async result checks it
- A reload pauses max(1s, 10x the fetch duration) and shows an answer only when its text differs; the graph data is re-fed only when the topology signature changed
- HTML reaches the DOM through insertHtml only, from escaped or sanitised strings
- A static copy never fetches

State:
- localStorage keys repo-map-graph-width and repo-map-graph-collapsed (layout preferences only)

## Directory

- [`ts/visualize/`](../visualize.md)

## Imports

- [`ts/index.ts`](../index.ts.md)
- [`ts/visualize/client-lib.ts`](client-lib.ts.md)
- [`ts/visualize/types.ts`](types.ts.md)
