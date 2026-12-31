# `packages/memory-store/ts/repo_map/visualize/client.ts`

Starts the map viewer in the browser: mounts its panels and runs the start page, top bar status and messages.
Entry: Browser client of the map viewer

The first code of the viewer to run in the page. It creates the shared app state, mounts sidebar, canvas, page panel and search palette, and then reacts to the app's events by switching between the list of repositories and one repository's graph.

Consumes:
- The page's fixed element ids, which must exist before it runs
- The app's state and events
- Repository summaries through the client's data module, which chooses between the embedded static document and the server

Provides:
- The start page: the list at once, then each available repository's counts as its summary arrives
- The top bar's heading, live indicator and parse error pill, plus load errors and the update toast
- The state colours as CSS variables, which the stylesheets rely on

Invariants:
- It never reaches into a panel's region; panels react to app events on their own
- An answer for a start page that was left or shown anew is dropped, by comparing generations

State:
- The app store and the start page's generation counter, both in module variables for the page's lifetime

Facts:
- The parse error pill and the load error box come hidden with the page template
- Escape clears the selection unless the event's default is prevented, so an overlay that closes on Escape must call `preventDefault`
- In a repository view the load error text shows only while no graph is loaded; a later failure only turns the live indicator to `Not live`

## Directory

- [`packages/memory-store/ts/repo_map/visualize/`](../visualize.md)

## Imports

- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client-lib.ts`](client-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/app.ts`](client/app.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/data.ts`](client/data.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/palette.ts`](client/palette.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/shell.ts`](client/shell.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/sidebar.ts`](client/sidebar.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/wiki.ts`](client/wiki.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/types.ts`](types.ts.md)
- [`src/frontend/lib/repo-map/canvas.ts`](../../../../../src/frontend/lib/repo-map/canvas.ts.md)
- [`src/frontend/lib/repo-map/dom.ts`](../../../../../src/frontend/lib/repo-map/dom.ts.md)
- [`src/frontend/lib/repo-map/nodes.ts`](../../../../../src/frontend/lib/repo-map/nodes.ts.md)
