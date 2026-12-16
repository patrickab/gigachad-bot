# `src/frontend/app/_components`

?

## Parent

- [`src/frontend/app/`](../app.md)

## Contents

| Name                                                          | Description |
| ------------------------------------------------------------- | --- |
| [`App.tsx`](_components/App.tsx.md)                           | ? |
| [`AppChrome.tsx`](_components/AppChrome.tsx.md)               | ? |
| [`AppEntry.dev.tsx`](_components/AppEntry.dev.tsx.md)         | ? |
| [`AppEntry.tsx`](_components/AppEntry.tsx.md)                 | The app as `app/page.tsx` renders it: server-rendered, then hydrated. |
| [`AppShell.tsx`](_components/AppShell.tsx.md)                 | ? |
| [`AppSidebar.tsx`](_components/AppSidebar.tsx.md)             | ? |
| [`TabContent.tsx`](_components/TabContent.tsx.md)             | ? |
| [`WorkspaceSurface.tsx`](_components/WorkspaceSurface.tsx.md) | The workspace's top bar and the surface of the tab's current mode (chat, Pi, canvas, document, workbench, factory,… |
| [`deepLink.ts`](_components/deepLink.ts.md)                   | ? |
| [`useTabChat.ts`](_components/useTabChat.ts.md)               | ? |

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
- [`src/frontend/features/learn/`](../features/learn.md)
- [`src/frontend/features/memory/`](../features/memory.md)
- [`src/frontend/features/navigation/`](../features/navigation.md)
- [`src/frontend/features/notebook/`](../features/notebook.md)
- [`src/frontend/features/pi/`](../features/pi.md)
- [`src/frontend/features/projects/`](../features/projects.md)
- [`src/frontend/features/settings/`](../features/settings.md)
- [`src/frontend/features/workbench/`](../features/workbench.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/backend/`](../lib/backend.md)
- [`src/frontend/lib/backend/api/`](../lib/backend/api.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
- [`src/frontend/packages/chat-ui/src/`](../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/app/`](../app.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`App`](_components/App.tsx.md#interface-App) | function | ×1 | ×1 | The whole app: the shell inside the providers every tab shares. | `src/frontend/app/_components/App.tsx:11-27` |
| [`AppEntry`](_components/App.tsx.md#interface-App) | re-export | ×1 | ×1 | from src/frontend/app/_components/App.tsx | `src/frontend/app/_components/AppEntry.tsx:6` |

**`App`** · `src/frontend/app/_components/App.tsx:11-27` · function · ×1 files · ×1 uses

```tsx
export function App()
```

The whole app: the shell inside the providers every tab shares.

**`AppEntry`** · `src/frontend/app/_components/AppEntry.tsx:6` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/app/_components/App.tsx`](_components/App.tsx.md#interface-App)
