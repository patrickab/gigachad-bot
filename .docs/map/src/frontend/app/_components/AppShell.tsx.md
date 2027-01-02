# `src/frontend/app/_components/AppShell.tsx`

The app's shell: holds the tabs, routes requests to open something to the right one, and runs the app-wide watchers.

The sidebar, the pickers, links and notifications ask to open something; the shell turns each request into a tab switch, a new tab, a change of the current tab or, for a stored canvas snapped elsewhere, that view. Navigation, memory, snapped views and terminals live here so they are shared while each tab keeps its own workspace.

Consumes:
- The tab manager's handle for opening, switching and relocating tabs
- The `?open=` link parameter
- A composer draft handed over by another host, taken once at startup
- File moves and document list changes from the data layer
- The user's default settings for new tabs
- The save of open document editors: the tab manager gets it to store unsaved text before a tab shows something else, and it runs before a view becomes a tab
- The save of a project's open documents, which the sidebar gets to run before it renames the project
- Each tab content's report that a reply starts or ends streaming into its chat

Provides:
- Opening a project returns to its last used tab, else its last tab, else starts a new chat
- A stored canvas is shown where it is open already (tab, sidebar, tab's side panel or window), else in a tab
- Tells the tab manager which tabs have a reply streaming, so that another chat opens in a new tab instead of stopping the reply
- Tabs, snapped views and passage comments follow renamed projects and moved files
- Pi run notifications, click hints and the Alt+D project dashboard for the whole app
- A Pi thread is marked read when its tab becomes the frontmost one while the page is visible
- A handed-over draft whose project could not be looked up, because reading this host's projects failed, lands in a new chat that says so

Invariants:
- The callbacks passed to the tab content and sidebar stay stable across renders unless the tab defaults change, because both are memoized

State:
- The last chat reveal, the notice for a new chat, the dashboard's project, the active tab and the open tab ids, in component state
- The last used tab of each project, and the tabs with a streaming reply, in refs

Facts:
- The open link and the handed-over draft are handled once the tab manager reports its tabs restored (`onTabsRestored`): earlier its handle holds the placeholder tab
- The chrome is an inline render function, so every render of the tab manager renders the chrome component again
- The dashboard is mounted only while open and its code loads on first use
- A closed tab's unsent new-chat draft is deleted; a tab the user closes also closes its views, one that goes with its deleted file leaves them floating
- A view whose document cannot be saved stays a view instead of becoming a tab

## Directory

- [`src/frontend/app/_components/`](../_components.md)

## Imports

- [`src/frontend/app/_components/AppChrome.tsx`](AppChrome.tsx.md)
- [`src/frontend/app/_components/TabContent.tsx`](TabContent.tsx.md)
- [`src/frontend/app/_components/deepLink.ts`](deepLink.ts.md)
- [`src/frontend/components/content/markdown/loadRenderer.ts`](../../components/content/markdown/loadRenderer.ts.md)
- [`src/frontend/components/content/passages/commentStore.ts`](../../components/content/passages/commentStore.ts.md)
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
- [`src/frontend/features/pi/composerInput.ts`](../../features/pi/composerInput.ts.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](../../features/pi/factory/snapFactoryView.tsx.md)
- [`src/frontend/features/pi/findings/snapFindingsView.tsx`](../../features/pi/findings/snapFindingsView.tsx.md)
- [`src/frontend/features/pi/repo-map/snapRepoMapView.tsx`](../../features/pi/repo-map/snapRepoMapView.tsx.md)
- [`src/frontend/features/plugins/snapPluginView.tsx`](../../features/plugins/snapPluginView.tsx.md)
- [`src/frontend/features/projects/LazyProjectDashboard.ts`](../../features/projects/LazyProjectDashboard.ts.md)
- [`src/frontend/features/schedules/snapScheduleView.tsx`](../../features/schedules/snapScheduleView.tsx.md)
- [`src/frontend/features/threads/notifications.ts`](../../features/threads/notifications.ts.md)
- [`src/frontend/features/workbench/snapWorkbenchView.tsx`](../../features/workbench/snapWorkbenchView.tsx.md)
- [`src/frontend/features/zettelkasten/snapZettelkastenView.tsx`](../../features/zettelkasten/snapZettelkastenView.tsx.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/domain/workbench.ts`](../../lib/domain/workbench.ts.md)
- [`src/frontend/lib/hostHandoff.ts`](../../lib/hostHandoff.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)
- [`src/frontend/packages/chat-ui/src/hints.css`](../../packages/chat-ui/src/hints.css.md)
- [`src/frontend/packages/chat-ui/src/hints.ts`](../../packages/chat-ui/src/hints.ts.md)

## Imported by

- [`src/frontend/app/_components/App.tsx`](App.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AppShell`](#interface-AppShell) | function | ×1 | ×1 |  | `src/frontend/app/_components/AppShell.tsx:59-309` |

<a id="interface-AppShell"></a>

**`AppShell`** · `src/frontend/app/_components/AppShell.tsx:59-309` · function · ×1 files · ×1 uses

```tsx
export function AppShell()
```
