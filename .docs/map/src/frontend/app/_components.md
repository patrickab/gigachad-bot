# `src/frontend/app/_components`

?

## Parent

- [`src/frontend/app/`](../app.md)

## Contents

| Name                                                          | Description |
| ------------------------------------------------------------- | --- |
| [`App.tsx`](_components/App.tsx.md)                           | ? |
| [`AppChrome.tsx`](_components/AppChrome.tsx.md)               | ? |
| [`AppEntry.dev.tsx`](_components/AppEntry.dev.tsx.md)         | The app entry under `next dev` (aliased in `next.config.mjs` in place of `AppEntry.tsx`): rendered in the browser only. |
| [`AppEntry.tsx`](_components/AppEntry.tsx.md)                 | The app as `app/page.tsx` renders it: server-rendered, then hydrated; the desktop app without a server address shows… |
| [`AppShell.tsx`](_components/AppShell.tsx.md)                 | The app's shell: the providers around the tabs, the tab manager with its chrome, and app-wide watchers. |
| [`AppSidebar.tsx`](_components/AppSidebar.tsx.md)             | Renders the app's one Sidebar for the tab in front, apart from every chat, so streamed tokens never re-render… |
| [`TabContent.tsx`](_components/TabContent.tsx.md)             | One tab's content: its chat, or the workspace item it shows (canvas, document, Pi thread, workbench, factory) beside it. |
| [`WorkspaceSurface.tsx`](_components/WorkspaceSurface.tsx.md) | The workspace's top bar and the surface of the tab's current mode (chat, Pi, canvas, document, workbench, factory,… |
| [`deepLink.ts`](_components/deepLink.ts.md)                   | ? |
| [`useTabChat.ts`](_components/useTabChat.ts.md)               | One tab's chat: history, turns, attachments and shortcuts, run in every mode so the chat survives mode switches. |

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
