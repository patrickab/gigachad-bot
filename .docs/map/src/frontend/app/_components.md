# `src/frontend/app/_components`

?

## Parent

- [`src/frontend/app/`](../app.md)

## Contents

| Name                                                          | Description |
| ------------------------------------------------------------- | --- |
| [`App.tsx`](_components/App.tsx.md)                           | The root of the desktop app: wraps the shell in the data every tab shares, such as settings and projects. |
| [`AppChrome.tsx`](_components/AppChrome.tsx.md)               | The frame shown once around all tabs: the sidebar, the pickers, the prompt editor and the Pi package gallery. |
| [`AppEntry.dev.tsx`](_components/AppEntry.dev.tsx.md)         | Development stand-in for the app entry that renders the app in the browser only. |
| [`AppEntry.tsx`](_components/AppEntry.tsx.md)                 | Decides at startup whether to show the app or, in a desktop app without a server, the server-address prompt. |
| [`AppShell.tsx`](_components/AppShell.tsx.md)                 | The app's shell: holds the tabs, routes every open action to the right one, and runs the app-wide watchers. |
| [`AppSidebar.tsx`](_components/AppSidebar.tsx.md)             | Connects the app's one sidebar to the tab in front, kept apart from the chat so streaming never re-renders it. |
| [`TabContent.tsx`](_components/TabContent.tsx.md)             | The content of one tab: its chat and the item it shows, with the file panel, file pickers and save dialog. |
| [`WorkspaceSurface.tsx`](_components/WorkspaceSurface.tsx.md) | Picks what a tab shows (chat, agent, canvas, document, workbench, factory or plugin) and the top bar to match. |
| [`deepLink.ts`](_components/deepLink.ts.md)                   | Reads the `?open=` link parameter that tells the app which chat, canvas or document to show at startup. |
| [`useTabChat.ts`](_components/useTabChat.ts.md)               | Runs one tab's chat: loads and saves its history, sends turns, handles attachments and keyboard shortcuts. |

## Imports from

- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/ambient/`](../features/ambient.md)
- [`src/frontend/features/chat/`](../features/chat.md)
- [`src/frontend/features/chat/composer/`](../features/chat/composer.md)
- [`src/frontend/features/editor/`](../features/editor.md)
- [`src/frontend/features/editor/architecture/`](../features/editor/architecture.md)
- [`src/frontend/features/editor/canvas/`](../features/editor/canvas.md)
- [`src/frontend/features/editor/diff/`](../features/editor/diff.md)
- [`src/frontend/features/editor/pdf/`](../features/editor/pdf.md)
- [`src/frontend/features/factory/`](../features/factory.md)
- [`src/frontend/features/latex/`](../features/latex.md)
- [`src/frontend/features/memory/`](../features/memory.md)
- [`src/frontend/features/navigation/`](../features/navigation.md)
- [`src/frontend/features/notebook/`](../features/notebook.md)
- [`src/frontend/features/pi/`](../features/pi.md)
- [`src/frontend/features/plugins/`](../features/plugins.md)
- [`src/frontend/features/projects/`](../features/projects.md)
- [`src/frontend/features/settings/`](../features/settings.md)
- [`src/frontend/features/workbench/`](../features/workbench.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
- [`src/frontend/lib/platform/`](../lib/platform.md)
- [`src/frontend/lib/settings/`](../lib/settings.md)
- [`src/frontend/packages/chat-ui/src/`](../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/app/`](../app.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AppEntry`](_components/AppEntry.tsx.md#interface-AppEntry) | function | ×1 | ×1 |  | `src/frontend/app/_components/AppEntry.tsx:30-40` |

**`AppEntry`** · `src/frontend/app/_components/AppEntry.tsx:30-40` · function · ×1 files · ×1 uses

```tsx
export function AppEntry()
```
