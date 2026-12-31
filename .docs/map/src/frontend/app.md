# `src/frontend/app`

The web frontend's pages by address: the main app, the phone UI, the presentation window and share links.

Each page gives a part of the app its address and, apart from `/m`, which forwards to the phone's sessions list, puts together views that are built in the frontend's features. The root layout wraps every page: before the first paint, its inline scripts apply the theme saved in the browser (dark without one) and load the user's colour scheme from the backend, if it has one; the frontend's shared code writes both scripts, so they follow the app's own rules. The global stylesheet turns the theme into the colours components use, while the scheme sets the colours of markdown and code.

The main page `/` sets up access to the backend, then hands over to the app shell in `_components`, which joins sidebar, tabs, chats and editors into one window; on phone-sized touch screens it also offers the phone UI. The phone pages, the presentation window and share links do not pass through the main page, so each sets up its backend access itself, the phone pages through their shared layout. On the main page and the phone pages, an app without a server address asks for one first.

## Boundaries

- The root layout must not depend on the request or the platform at render time: it is prerendered into the static export (`layout.tsx`)
- Components take their colours from the purpose-named colour tokens of the global stylesheet; Tailwind's default palette is wiped, so a class such as `text-zinc-400` compiles to nothing (`globals.css`)

## Where to change

- Add a theme colour, which needs a value for dark and for light; most existing values are set in `src/frontend/packages/chat-ui/src/palette.css`: `src/frontend/app/globals.css`
- Add or reorder a script that runs before the first paint; the theme and stylesheet scripts themselves come from `src/frontend/lib`: `src/frontend/app/layout.tsx`
- Change how opening an item leads to a tab, or which view a tab shows: `src/frontend/app/_components`

## Parent

- [`src/frontend/`](../frontend.md)

## Contents

| Name                                 | Description |
| ------------------------------------ | --- |
| [`_components/`](app/_components.md) | The desktop app's shell: starts the app and joins sidebar, tabs, chats and editors into one window. |
| [`m/`](app/m.md)                     | The web addresses of the phone UI under `/m`: one page per phone screen, installable to the home screen. |
| [`present/`](app/present.md)         | The presentation window `/present`: shows a PDF slide deck to the audience or in the presenter's view. |
| [`share/`](app/share.md)             | The page behind a share link: shows the one canvas or file the link grants, without the app around it. |
| [`globals.css`](app/globals.css.md)  | The app's global stylesheet: colour tokens for dark and light, glass mode, and the styling of shared surfaces. |
| [`layout.tsx`](app/layout.tsx.md)    | The HTML shell around every page: fonts, metadata and the small scripts that must run before the app starts. |
| [`page.tsx`](app/page.tsx.md)        | The main page `/`: connects the frontend to its backend and shows the whole app. |

## Entry points

- [`src/frontend/app/layout.tsx`](app/layout.tsx.md) — Root layout: the document every page of the frontend is rendered into
- [`src/frontend/app/page.tsx`](app/page.tsx.md) — Main app page `/`

## Imports from

- [`src/frontend/components/content/markdown/`](components/content/markdown.md)
- [`src/frontend/components/content/passages/`](components/content/passages.md)
- [`src/frontend/components/ui/`](components/ui.md)
- [`src/frontend/components/ui/snap-view/`](components/ui/snap-view.md)
- [`src/frontend/components/ui/top-bar/`](components/ui/top-bar.md)
- [`src/frontend/contexts/`](contexts.md)
- [`src/frontend/features/ambient/`](features/ambient.md)
- [`src/frontend/features/chat/`](features/chat.md)
- [`src/frontend/features/conversation/`](features/conversation.md)
- [`src/frontend/features/conversation/composer/`](features/conversation/composer.md)
- [`src/frontend/features/editor/`](features/editor.md)
- [`src/frontend/features/editor/architecture/`](features/editor/architecture.md)
- [`src/frontend/features/editor/canvas/`](features/editor/canvas.md)
- [`src/frontend/features/editor/diff/`](features/editor/diff.md)
- [`src/frontend/features/editor/pdf/`](features/editor/pdf.md)
- [`src/frontend/features/factory/`](features/factory.md)
- [`src/frontend/features/factory/panel/`](features/factory/panel.md)
- [`src/frontend/features/latex/`](features/latex.md)
- [`src/frontend/features/latex/present/`](features/latex/present.md)
- [`src/frontend/features/memory/`](features/memory.md)
- [`src/frontend/features/mobile/`](features/mobile.md)
- [`src/frontend/features/mobile/canvas/`](features/mobile/canvas.md)
- [`src/frontend/features/mobile/chat/`](features/mobile/chat.md)
- [`src/frontend/features/mobile/factory/`](features/mobile/factory.md)
- [`src/frontend/features/mobile/files/`](features/mobile/files.md)
- [`src/frontend/features/mobile/new/`](features/mobile/new.md)
- [`src/frontend/features/mobile/sessions/`](features/mobile/sessions.md)
- [`src/frontend/features/mobile/thread/`](features/mobile/thread.md)
- [`src/frontend/features/mobile/workbench/`](features/mobile/workbench.md)
- [`src/frontend/features/navigation/`](features/navigation.md)
- [`src/frontend/features/notebook/`](features/notebook.md)
- [`src/frontend/features/pi/`](features/pi.md)
- [`src/frontend/features/pi/factory/`](features/pi/factory.md)
- [`src/frontend/features/pi/findings/`](features/pi/findings.md)
- [`src/frontend/features/pi/repo-map/`](features/pi/repo-map.md)
- [`src/frontend/features/pi/session-page/`](features/pi/session-page.md)
- [`src/frontend/features/plugins/`](features/plugins.md)
- [`src/frontend/features/projects/`](features/projects.md)
- [`src/frontend/features/schedules/`](features/schedules.md)
- [`src/frontend/features/settings/`](features/settings.md)
- [`src/frontend/features/sharing/`](features/sharing.md)
- [`src/frontend/features/workbench/`](features/workbench.md)
- [`src/frontend/features/zettelkasten/`](features/zettelkasten.md)
- [`src/frontend/hooks/`](hooks.md)
- [`src/frontend/lib/`](lib.md)
- [`src/frontend/lib/client/`](lib/client.md)
- [`src/frontend/lib/domain/`](lib/domain.md)
- [`src/frontend/lib/perf/`](lib/perf.md)
- [`src/frontend/lib/settings/`](lib/settings.md)
- [`src/frontend/lib/theme/`](lib/theme.md)
- [`src/frontend/packages/chat-ui/src/`](packages/chat-ui/src.md)
