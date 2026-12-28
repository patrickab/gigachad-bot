# `src/frontend/app/m`

The web addresses of the phone UI under `/m`: one page per phone screen, installable to the home screen.

The pages give the phone's screens their addresses, and the page of a single item also reads from its address what to show; the screens themselves are built in the frontend's mobile feature, `src/frontend/features/mobile`.

Opening `/m` forwards to the sessions list, the start screen, from which a saved chat or an agent session opens on its own page. Drawing canvases and workbench documents each have a list page that leads to a page for the single item; further pages show the mounted files, start a new session, chat or task, and show the factory's tasks and waves (background coding work and groups of it). What the page of a single item shows is named in its address, and the file page's address also says where Back leads. The shared layout (`layout.tsx`) renders the pages in the browser only, lets the screens reach under the phone's notch, asks for the server address first where the app has none, and carries what a phone needs to install the UI as an app; the frame of each screen, from the mobile feature, sets up the data layer.

## Boundaries

- Screens and their logic belong in `src/frontend/features/mobile`, not in these pages
- Redirects run in the browser: the frontend is a static export without server redirects
- No service worker: its cache would serve stale code after a deploy

## Where to change

- Change the start screen that `/m` opens: `src/frontend/app/m/page.tsx`
- Change the icons or theme colour of the installed phone app: `src/frontend/app/m/layout.tsx`

## Parent

- [`src/frontend/app/`](../app.md)

## Contents

| Name                            | Description |
| ------------------------------- | --- |
| [`canvas/`](m/canvas.md)        | The phone page `/m/canvas`: shows one drawing canvas full screen, read-only. |
| [`canvases/`](m/canvases.md)    | The phone page `/m/canvases`: lists the global drawing canvases and those of active projects to open. |
| [`chat/`](m/chat.md)            | The phone page `/m/chat`: shows one saved chat as a conversation. |
| [`document/`](m/document.md)    | The phone page `/m/document`: shows one Markdown or LaTeX document rendered, together with its chat. |
| [`factory/`](m/factory.md)      | ? |
| [`file/`](m/file.md)            | The phone page `/m/file`: shows a file attached to a canvas full screen, as Markdown, plot, PDF or diagram. |
| [`files/`](m/files.md)          | ? |
| [`new/`](m/new.md)              | ? |
| [`sessions/`](m/sessions.md)    | The phone page `/m/sessions`: the phone UI's start screen, listing agent sessions and chats together, with search. |
| [`task/`](m/task.md)            | ? |
| [`thread/`](m/thread.md)        | The phone page `/m/thread`: shows one agent session as a live conversation. |
| [`wave/`](m/wave.md)            | ? |
| [`workbench/`](m/workbench.md)  | The phone page `/m/workbench`: lists each active project's Markdown and LaTeX documents to open. |
| [`layout.tsx`](m/layout.tsx.md) | The frame of the phone UI under `/m`: an edge-to-edge viewport and what installs it to the home screen. |
| [`page.tsx`](m/page.tsx.md)     | The phone UI's start page `/m`, which forwards to the list of sessions. |

## Entry points

- [`src/frontend/app/m/page.tsx`](m/page.tsx.md) — Phone UI start page `/m`

## Imports from

- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/features/mobile/`](../features/mobile.md)
- [`src/frontend/features/mobile/canvas/`](../features/mobile/canvas.md)
- [`src/frontend/features/mobile/chat/`](../features/mobile/chat.md)
- [`src/frontend/features/mobile/factory/`](../features/mobile/factory.md)
- [`src/frontend/features/mobile/files/`](../features/mobile/files.md)
- [`src/frontend/features/mobile/new/`](../features/mobile/new.md)
- [`src/frontend/features/mobile/sessions/`](../features/mobile/sessions.md)
- [`src/frontend/features/mobile/thread/`](../features/mobile/thread.md)
- [`src/frontend/features/mobile/workbench/`](../features/mobile/workbench.md)
- [`src/frontend/features/settings/`](../features/settings.md)
- [`src/frontend/lib/`](../lib.md)
