# `packages/memory-store/apps/repo-map-explorer/page/index.html`

The explorer desktop app's own page, where the user enters the address of the repo-map server.

The app's window starts here; once a server is chosen, the page is replaced by the explorer that server delivers.

Consumes:
- The bundled `main.js` beside it in `dist/`

Provides:
- The address form and message line the page script fills

Facts:
- The form is hidden until the script shows it
- The page script finds its elements by id and assumes they exist, so ids must change in both files

## Directory

- [`packages/memory-store/apps/repo-map-explorer/page/`](../page.md)
