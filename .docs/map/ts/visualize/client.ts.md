# `ts/visualize/client.ts`

Entry of the viewer's browser bundle: creates the app store, mounts shell and panels, owns start view and status.
Entry: Browser bundle entry of the viewer page

Creates the app store of client/app.ts, mounts the shell and the four panels into their regions, and itself shows the start view (repository list with per-repository graph summaries), the topbar heading, live and parse-error pills, a failed first load, the reload toast and Esc.

Consumes:
- createExplorerApp and its events (client/app.ts)
- mountShell, mountSidebar, mountCanvas, mountWiki, mountPalette (client/)
- loadGraph and staticDocument (client/data.ts) for start-view entries
- client-lib.ts start-page and notice helpers

Provides:
- Nothing exported; runs on load

Invariants:
- Never builds content inside a panel's region
- Start-view entries of a left start view are dropped by a generation counter
- The topbar heading reads `<repository> · loading…` until the graph's summary or a failed first load replaces it
- Esc clears the selection unless the event is already defaultPrevented (an open palette or switcher menu)
- HTML reaches the DOM through insertHtml only, from escaped strings

## Directory

- [`ts/visualize/`](../visualize.md)

## Imports

- [`ts/index.ts`](../index.ts.md)
- [`ts/visualize/client-lib.ts`](client-lib.ts.md)
- [`ts/visualize/client/app.ts`](client/app.ts.md)
- [`ts/visualize/client/canvas.ts`](client/canvas.ts.md)
- [`ts/visualize/client/data.ts`](client/data.ts.md)
- [`ts/visualize/client/dom.ts`](client/dom.ts.md)
- [`ts/visualize/client/palette.ts`](client/palette.ts.md)
- [`ts/visualize/client/shell.ts`](client/shell.ts.md)
- [`ts/visualize/client/sidebar.ts`](client/sidebar.ts.md)
- [`ts/visualize/client/wiki.ts`](client/wiki.ts.md)
