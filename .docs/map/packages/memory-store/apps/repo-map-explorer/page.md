# `packages/memory-store/apps/repo-map-explorer/page`

Web code bundled into the explorer desktop app: its server address page and the zoom script for every page.

The explorer itself is delivered by a repo-map server, so the app needs a page of its own to ask which server to open, and a script that gives pages unaware of the desktop window their zoom keys.

At app start the page script looks for a stored address. Without one it shows the form, normalises what the user entered and has the app's Rust side store it; then it checks that the server is reachable and replaces itself with the server's explorer page, or shows the prompt again with the reason. Separately, the app adds `shell.ts` to every page it loads, which restores the stored zoom and changes it on key presses. Address and zoom are both stored by the Rust side, not here.

## Boundaries

- The app is reached only through the commands its Rust side offers and its permissions allow
- Both scripts must be bundled to `dist/` before the Rust build, which embeds them

## Where to change

- Change which server addresses are accepted; the Rust side rechecks their shape and must agree: `packages/memory-store/apps/repo-map-explorer/page/address.ts`
- Change the zoom keys, range, steps or default: `packages/memory-store/apps/repo-map-explorer/page/zoom.ts`

## Parent

- [`packages/memory-store/apps/repo-map-explorer/`](../repo-map-explorer.md)

## Contents

| Name                               | Description |
| ---------------------------------- | --- |
| [`address.ts`](page/address.ts.md) | Turns a server address as the user pasted it into the exact page address the explorer app opens. |
| [`index.html`](page/index.html.md) | The explorer desktop app's own page, where the user enters the address of the repo-map server. |
| [`main.ts`](page/main.ts.md)       | Script of the explorer app's start page: asks for the server address, stores it and opens the explorer. |
| [`shell.ts`](page/shell.ts.md)     | Script the explorer app runs in every page it shows, giving the window its zoom keys and Ctrl+wheel zoom. |
| [`zoom.ts`](page/zoom.ts.md)       | Decides which page zoom a key press or Ctrl+wheel step asks for in the explorer desktop app. |

## Imports from

- [`src/frontend/lib/`](../../../../src/frontend/lib.md)
