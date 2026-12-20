# `src/frontend/app/_components/AppShell.tsx`

The app's shell: the providers around the tabs, the tab manager with its chrome, and app-wide watchers.

## Directory

- [`src/frontend/app/_components/`](../_components.md)

## Imports

- [`src/frontend/app/_components/AppChrome.tsx`](AppChrome.tsx.md)
- [`src/frontend/app/_components/TabContent.tsx`](TabContent.tsx.md)
- [`src/frontend/app/_components/deepLink.ts`](deepLink.ts.md)
- [`src/frontend/components/ui/ContentArea.tsx`](../../components/ui/ContentArea.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/ambient/AmbientBackdrop.tsx`](../../features/ambient/AmbientBackdrop.tsx.md)
- [`src/frontend/features/chat/ChatContainer.tsx`](../../features/chat/ChatContainer.tsx.md)
- [`src/frontend/features/chat/EnabledToolsContext.tsx`](../../features/chat/EnabledToolsContext.tsx.md)
- [`src/frontend/features/chat/composer/useComposerDraft.ts`](../../features/chat/composer/useComposerDraft.ts.md)
- [`src/frontend/features/editor/ShellTerminal.tsx`](../../features/editor/ShellTerminal.tsx.md)
- [`src/frontend/features/learn/LearnProvider.tsx`](../../features/learn/LearnProvider.tsx.md)
- [`src/frontend/features/memory/MemoryViewer.tsx`](../../features/memory/MemoryViewer.tsx.md)
- [`src/frontend/features/memory/MemoryViewerContext.tsx`](../../features/memory/MemoryViewerContext.tsx.md)
- [`src/frontend/features/navigation/BranchContext.tsx`](../../features/navigation/BranchContext.tsx.md)
- [`src/frontend/features/navigation/ProviderUsage.tsx`](../../features/navigation/ProviderUsage.tsx.md)
- [`src/frontend/features/navigation/SidebarContext.tsx`](../../features/navigation/SidebarContext.tsx.md)
- [`src/frontend/features/navigation/TabManager.tsx`](../../features/navigation/TabManager.tsx.md)
- [`src/frontend/features/navigation/tabs.ts`](../../features/navigation/tabs.ts.md)
- [`src/frontend/features/notebook/useKernelShutdown.ts`](../../features/notebook/useKernelShutdown.ts.md)
- [`src/frontend/features/pi/notifications.ts`](../../features/pi/notifications.ts.md)
- [`src/frontend/features/projects/LazyProjectDashboard.ts`](../../features/projects/LazyProjectDashboard.ts.md)
- [`src/frontend/features/threads/threadSessions.ts`](../../features/threads/threadSessions.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/lib/backend/fileEvents.ts`](../../lib/backend/fileEvents.ts.md)
- [`src/frontend/lib/backend/resources.ts`](../../lib/backend/resources.ts.md)
- [`src/frontend/packages/chat-ui/src/hints.css`](../../packages/chat-ui/src/hints.css.md)
- [`src/frontend/packages/chat-ui/src/hints.ts`](../../packages/chat-ui/src/hints.ts.md)

## Imported by

- [`src/frontend/app/_components/App.tsx`](App.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AppShell`](#interface-AppShell) | function | ×1 | ×1 | Keep project navigation and memory shared while each tab retains its own workspace. | `src/frontend/app/_components/AppShell.tsx:42-196` |

<a id="interface-AppShell"></a>

**`AppShell`** · `src/frontend/app/_components/AppShell.tsx:42-196` · function · ×1 files · ×1 uses

```tsx
export function AppShell()
```

Keep project navigation and memory shared while each tab retains its own workspace.
