# `src/frontend/app/share`

The page behind a share link: shows the one canvas or file the link grants, without the app around it.

Whoever holds a link can open that one item and nothing else. The link carries its secret after the `#` of the address, a part that is never sent to the page's host. With that secret the page asks the backend for the item, then shows a canvas in the canvas viewer and any other file in a frame drawn by the browser. An invalid or revoked link gets a notice instead.

## Boundaries

- The secret must stay in the address fragment, never in the path or query
- The page configures its backend access itself before any request, because it does not pass through the main page's setup
- Isolation of a shared file comes from the backend's response headers; the frame here adds none

## Parent

- [`src/frontend/app/`](../app.md)

## Contents

| Name                            | Description |
| ------------------------------- | --- |
| [`page.tsx`](share/page.tsx.md) | The page behind a share link: shows the one canvas or file the link grants, full screen. |

## Entry points

- [`src/frontend/app/share/page.tsx`](share/page.tsx.md) — Share link page `/share#<secret>`

## Imports from

- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/features/editor/canvas/`](../features/editor/canvas.md)
- [`src/frontend/features/sharing/`](../features/sharing.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
