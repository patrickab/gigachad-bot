# `src/frontend/app/share`

The page behind a share link: shows the one canvas or file the link grants, without the app around it.

Whoever holds a link can open that one item and nothing else. The link carries its secret after the `#` of the address, a part the browser leaves out when it loads the page. With that secret the page asks the backend for the item, then opens a canvas in the canvas editor, where the holder can change it, and shows any other file in a frame drawn by the browser. An invalid or revoked link gets a notice instead, and any other failed load can be retried.

## Boundaries

- The link must carry the secret in the address fragment, never in its path or query; the page's own requests then send it to the backend in their path
- The page configures its backend access itself before any request, because it does not pass through the main page's setup
- Isolation of a shared file comes from the backend's response headers, which leave a PDF without a sandbox; the frame here adds none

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
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/editor/canvas/`](../features/editor/canvas.md)
- [`src/frontend/features/sharing/`](../features/sharing.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
