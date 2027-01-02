# `src/frontend/app/_components`

The desktop app's shell: starts the app and joins sidebar, tabs, chats and editors into one window.

The features (chat, canvas, documents, agent sessions, factory and others) are built elsewhere. This is where they are put together: what is shared by the whole app, what belongs to one tab, and which view a tab shows.

`AppEntry.tsx` first decides whether the app may start: a desktop app without a server address asks for one, and no request is sent before that. `App.tsx` then mounts the providers that load the shared data, and `AppShell.tsx` connects the tabs, which the navigation feature's tab manager holds, with the rest: through it a request to open something from the sidebar, a picker, a link or a notification becomes a tab switch, a new tab or a change of the current tab. Some requests do not pass it: the tab picker switches tabs itself, and a view can change what its own tab shows. Inside a tab, `TabContent.tsx` runs the chat through `useTabChat.ts` and hands it to `WorkspaceSurface.tsx`, which picks the view and top bar from the tab's item. The chat keeps running while its tab shows something else, and messages stay in the tab so that a streamed reply does not redraw the rest of the app.

Closing, replacing or floating what a tab shows ends its editors, so their unsaved text is stored first through the editor feature's `openDocuments`: `AppShell.tsx` hands the tab manager the function that saves, `TabContent.tsx` lets a tab's id stand for all its editors, and the surface's close buttons, `FloatViewButton.tsx` and `CanvasLedge.tsx` leave only once the save went through.

## Boundaries

- Only the app's page level (`src/frontend/app/`) imports from here, and only the app entry; features never do
- The app entry is imported as `@/app/_components/AppEntry`: the development server swaps in its browser-only stand-in by that path
- Callbacks handed to the sidebar and the tabs must stay stable, because their memoization depends on it

## Where to change

- Let a tab show a new kind of item: `src/frontend/app/_components/WorkspaceSurface.tsx`
- Change which tab opens when a project is chosen: `src/frontend/app/_components/AppShell.tsx`
- Change how leaving, floating or moving a tab's item treats unsaved text: `src/frontend/app/_components/CanvasLedge.tsx`, `src/frontend/app/_components/FloatViewButton.tsx`, `src/frontend/app/_components/WorkspaceSurface.tsx`
- Change how a new chat starts an agent session in a folder: `src/frontend/app/_components/TabContent.tsx`
- Change a chat's shortcuts, saving or loading: `src/frontend/app/_components/useTabChat.ts`
- Allow startup links to open another kind of item: `src/frontend/app/_components/AppShell.tsx`, `src/frontend/app/_components/deepLink.ts`

## Parent

- [`src/frontend/app/`](../app.md)

## Contents

| Name                                                          | Description |
| ------------------------------------------------------------- | --- |
| [`App.tsx`](_components/App.tsx.md)                           | The root of the desktop app: wraps the shell in the data every tab shares, such as settings and projects. |
| [`AppChrome.tsx`](_components/AppChrome.tsx.md)               | The frame shown once around all tabs: the sidebar, the pickers and the windows the settings menu opens. |
| [`AppEntry.dev.tsx`](_components/AppEntry.dev.tsx.md)         | Development stand-in for the app entry that renders the app in the browser only. |
| [`AppEntry.tsx`](_components/AppEntry.tsx.md)                 | Decides at startup whether to show the app or, in a desktop app without a server, the server-address prompt. |
| [`AppShell.tsx`](_components/AppShell.tsx.md)                 | The app's shell: holds the tabs, routes requests to open something to the right one, and runs the app-wide watchers. |
| [`AppSidebar.tsx`](_components/AppSidebar.tsx.md)             | Connects the app's one sidebar to the tab in front, kept apart from the chat so streaming never re-renders it. |
| [`CanvasLedge.tsx`](_components/CanvasLedge.tsx.md)           | The ledge of a canvas that fills the center: it takes the canvas into the left sidebar, and what it was opened over… |
| [`FloatViewButton.tsx`](_components/FloatViewButton.tsx.md)   | Button that moves what a tab shows into a floating window, by clicking or dragging it out. |
| [`TabContent.tsx`](_components/TabContent.tsx.md)             | The content of one tab: its chat and the item it shows, with the file panel, file pickers and save dialog. |
| [`WorkspaceSurface.tsx`](_components/WorkspaceSurface.tsx.md) | Picks what a tab shows (chat, agent, document, workbench, factory, view, plugin) and the top bar to match. |
| [`deepLink.ts`](_components/deepLink.ts.md)                   | Reads the `?open=` link parameter that tells the app which chat or workspace item to show at startup. |
| [`useTabChat.ts`](_components/useTabChat.ts.md)               | Runs one tab's chat: loads and saves its history, sends turns, handles attachments and keyboard shortcuts. |
| [`useTabRecording.ts`](_components/useTabRecording.ts.md)     | Reports to the performance records which screen the front tab shows and when the app has finished loading. |

## Imports from

- [`src/frontend/components/content/markdown/`](../components/content/markdown.md)
- [`src/frontend/components/content/passages/`](../components/content/passages.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/components/ui/snap-view/`](../components/ui/snap-view.md)
- [`src/frontend/components/ui/top-bar/`](../components/ui/top-bar.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/ambient/`](../features/ambient.md)
- [`src/frontend/features/chat/`](../features/chat.md)
- [`src/frontend/features/conversation/`](../features/conversation.md)
- [`src/frontend/features/conversation/composer/`](../features/conversation/composer.md)
- [`src/frontend/features/editor/`](../features/editor.md)
- [`src/frontend/features/editor/architecture/`](../features/editor/architecture.md)
- [`src/frontend/features/editor/canvas/`](../features/editor/canvas.md)
- [`src/frontend/features/editor/diff/`](../features/editor/diff.md)
- [`src/frontend/features/editor/pdf/`](../features/editor/pdf.md)
- [`src/frontend/features/factory/`](../features/factory.md)
- [`src/frontend/features/factory/panel/`](../features/factory/panel.md)
- [`src/frontend/features/latex/`](../features/latex.md)
- [`src/frontend/features/memory/`](../features/memory.md)
- [`src/frontend/features/navigation/`](../features/navigation.md)
- [`src/frontend/features/notebook/`](../features/notebook.md)
- [`src/frontend/features/pi/`](../features/pi.md)
- [`src/frontend/features/pi/factory/`](../features/pi/factory.md)
- [`src/frontend/features/pi/findings/`](../features/pi/findings.md)
- [`src/frontend/features/pi/repo-map/`](../features/pi/repo-map.md)
- [`src/frontend/features/plugins/`](../features/plugins.md)
- [`src/frontend/features/projects/`](../features/projects.md)
- [`src/frontend/features/schedules/`](../features/schedules.md)
- [`src/frontend/features/settings/`](../features/settings.md)
- [`src/frontend/features/sharing/`](../features/sharing.md)
- [`src/frontend/features/threads/`](../features/threads.md)
- [`src/frontend/features/workbench/`](../features/workbench.md)
- [`src/frontend/features/zettelkasten/`](../features/zettelkasten.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
- [`src/frontend/lib/perf/`](../lib/perf.md)
- [`src/frontend/lib/settings/`](../lib/settings.md)
- [`src/frontend/packages/chat-ui/src/`](../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/app/`](../app.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AppEntry`](_components/AppEntry.tsx.md#interface-AppEntry) | function | ×1 | ×1 |  | `src/frontend/app/_components/AppEntry.tsx:19-29` |

**`AppEntry`** · `src/frontend/app/_components/AppEntry.tsx:19-29` · function · ×1 files · ×1 uses

```tsx
export function AppEntry()
```
