# `src/frontend/app/_components/AppShell.tsx`

The app's shell: holds the tabs, routes requests to open something to the right one, and runs the app-wide watchers.

The sidebar, the pickers, links and notifications ask to open something; the shell turns each request into a tab switch, a new tab, a change of the current tab or, for a stored canvas, a floating view. Navigation, memory, snapped views and terminals live here so they are shared while each tab keeps its own workspace.

Consumes:
- The tab manager's handle for opening, switching and relocating tabs
- The `?open=` link parameter
- A composer draft handed over by another host, taken once at startup
- File moves and document list changes from the data layer
- The user's default settings for new tabs

Provides:
- Opening a project returns to its last used tab, else its last tab, else starts a new chat
- A stored canvas is shown where it is open already, else in a new floating window
- Tabs, snapped views and passage comments follow renamed projects and moved files
- Pi run notifications, click hints and the Alt+D project dashboard for the whole app
- A Pi thread is marked read when its tab becomes the frontmost one while the page is visible
- A handed-over draft whose project could not be looked up, because reading this host's projects failed, lands in a new chat that says so

Invariants:
- The callbacks passed to the tabs stay stable across renders unless the tab defaults change, because tab content and sidebar are memoized on them

State:
- The last chat reveal, the notice for a new chat, the dashboard's project, the active tab and the open tab ids, in component state
- The last used tab of each project, in a ref

Facts:
- The open link is handled one timer tick after mounting: right after the first commit the tab manager's handle still holds the placeholder tab, not the tabs restored from session storage, and the link would open nothing
- The chrome is an inline render function, so every render of the tab manager renders the chrome component again
- The dashboard is mounted only while open and its code loads on first use
- Closing a tab deletes the draft of its unsent new chat and closes its views

## Directory

- [`src/frontend/app/_components/`](../_components.md)

## Imports

- [`src/frontend/app/_components/AppChrome.tsx`](AppChrome.tsx.md)
- [`src/frontend/app/_components/TabContent.tsx`](TabContent.tsx.md)
- [`src/frontend/app/_components/deepLink.ts`](deepLink.ts.md)
- [`src/frontend/components/content/markdown/loadRenderer.ts`](../../components/content/markdown/loadRenderer.ts.md)
- [`src/frontend/components/content/passages/commentStore.ts`](../../components/content/passages/commentStore.ts.md)
- [`src/frontend/components/ui/SidebarTakeover.tsx`](../../components/ui/SidebarTakeover.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapContent.tsx`](../../components/ui/snap-view/SnapContent.tsx.md)
- [`src/frontend/components/ui/snap-view/SnapWindows.tsx`](../../components/ui/snap-view/SnapWindows.tsx.md)
- [`src/frontend/components/ui/snap-view/content.ts`](../../components/ui/snap-view/content.ts.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](../../components/ui/snap-view/defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](../../components/ui/snap-view/openViews.ts.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](../../components/ui/snap-view/sidebarTools.ts.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/ambient/AmbientBackdrop.tsx`](../../features/ambient/AmbientBackdrop.tsx.md)
- [`src/frontend/features/chat/ChatContainer.tsx`](../../features/chat/ChatContainer.tsx.md)
- [`src/frontend/features/conversation/composer/useComposerDraft.ts`](../../features/conversation/composer/useComposerDraft.ts.md)
- [`src/frontend/features/editor/ShellTerminal.tsx`](../../features/editor/ShellTerminal.tsx.md)
- [`src/frontend/features/editor/canvas/oldScratch.ts`](../../features/editor/canvas/oldScratch.ts.md)
- [`src/frontend/features/editor/openDocuments.ts`](../../features/editor/openDocuments.ts.md)
- [`src/frontend/features/editor/snapViews.tsx`](../../features/editor/snapViews.tsx.md)
- [`src/frontend/features/factory/panel/agentWindow.ts`](../../features/factory/panel/agentWindow.ts.md)
- [`src/frontend/features/factory/snapAgentView.tsx`](../../features/factory/snapAgentView.tsx.md)
- [`src/frontend/features/memory/snapMemoryView.tsx`](../../features/memory/snapMemoryView.tsx.md)
- [`src/frontend/features/navigation/BranchContext.tsx`](../../features/navigation/BranchContext.tsx.md)
- [`src/frontend/features/navigation/ProviderUsage.tsx`](../../features/navigation/ProviderUsage.tsx.md)
- [`src/frontend/features/navigation/SidebarContext.tsx`](../../features/navigation/SidebarContext.tsx.md)
- [`src/frontend/features/navigation/TabManager.tsx`](../../features/navigation/TabManager.tsx.md)
- [`src/frontend/features/navigation/tabs.ts`](../../features/navigation/tabs.ts.md)
- [`src/frontend/features/notebook/useKernelShutdown.ts`](../../features/notebook/useKernelShutdown.ts.md)
- [`src/frontend/features/pi/PiTab.tsx`](../../features/pi/PiTab.tsx.md)
- [`src/frontend/features/pi/composerInput.ts`](../../features/pi/composerInput.ts.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](../../features/pi/factory/snapFactoryView.tsx.md)
- [`src/frontend/features/pi/findings/snapFindingsView.tsx`](../../features/pi/findings/snapFindingsView.tsx.md)
- [`src/frontend/features/pi/notifications.ts`](../../features/pi/notifications.ts.md)
- [`src/frontend/features/plugins/snapPluginView.tsx`](../../features/plugins/snapPluginView.tsx.md)
- [`src/frontend/features/projects/LazyProjectDashboard.ts`](../../features/projects/LazyProjectDashboard.ts.md)
- [`src/frontend/features/schedules/snapScheduleView.tsx`](../../features/schedules/snapScheduleView.tsx.md)
- [`src/frontend/features/workbench/snapWorkbenchView.tsx`](../../features/workbench/snapWorkbenchView.tsx.md)
- [`src/frontend/features/zettelkasten/snapZettelkastenView.tsx`](../../features/zettelkasten/snapZettelkastenView.tsx.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/domain/workbench.ts`](../../lib/domain/workbench.ts.md)
- [`src/frontend/lib/hostHandoff.ts`](../../lib/hostHandoff.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../lib/settings/deviceSettings.ts.md)
- [`src/frontend/packages/chat-ui/src/hints.css`](../../packages/chat-ui/src/hints.css.md)
- [`src/frontend/packages/chat-ui/src/hints.ts`](../../packages/chat-ui/src/hints.ts.md)

## Imported by

- [`src/frontend/app/_components/App.tsx`](App.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AppShell`](#interface-AppShell) | function | ×1 | ×1 | Keep project navigation and memory shared while each tab retains its own workspace. | `src/frontend/app/_components/AppShell.tsx:64-312` |

<a id="interface-AppShell"></a>

**`AppShell`** · `src/frontend/app/_components/AppShell.tsx:64-312` · function · ×1 files · ×1 uses

```tsx
export function AppShell()
```

Keep project navigation and memory shared while each tab retains its own workspace.
