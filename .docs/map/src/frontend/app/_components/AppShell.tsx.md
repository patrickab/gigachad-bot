# `src/frontend/app/_components/AppShell.tsx`

The app's shell: holds the tabs, routes requests to open something to the right one, and runs the app-wide watchers.

The sidebar, the chat and session pickers, links and notifications ask to open something; the shell, through the tab manager, turns each request into a tab switch, a new tab or a change of the current tab. Navigation and memory live here so they are shared, and so do the terminals, one per tab, while each tab keeps its own workspace.

Consumes:
- The tab manager's handle for opening, switching and relocating tabs
- The `?open=` link parameter, parsed by `deepLink.ts`
- File moves and document list changes from the data layer
- The user's default settings for new tabs

Provides:
- Opening a project returns to its last used tab, else its last tab, else starts a new chat
- Tabs follow projects renamed and chats moved in this window, and files moved on this or another device
- Pi run notifications, the click hints and the project dashboard for the whole app
- A clicked run notification goes to the tab holding the thread, also one hiding it behind its chat, else opens the thread in a new tab
- A chat branch opens in the tab that asked for it, also when another tab is in front by then
- A Pi thread is marked read when its tab becomes the frontmost one while the page is visible

Invariants:
- The callbacks passed to the chrome and the tabs change only with the user's defaults for new tabs (a newly used model), because the sidebar and the tab content are memoized on them

State:
- The last chat reveal, the dashboard's project, the active tab and the open tab ids, in component state
- The last used tab of each project, in a ref that a reload clears

Facts:
- The run notifications start once per mount: restarting them closes the open notifications and forgets the seen statuses
- The open link is handled once, after the first commit, because the tab manager's handle does not exist earlier; a valid parameter is then removed from the address, a malformed one stays
- Closing a tab also deletes the draft of its unsent new chat
- The list of tab ids keeps its identity while the ids are unchanged, so a mere tab update does not re-render the terminals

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
- [`src/frontend/features/memory/MemoryViewer.tsx`](../../features/memory/MemoryViewer.tsx.md)
- [`src/frontend/features/memory/MemoryViewerContext.tsx`](../../features/memory/MemoryViewerContext.tsx.md)
- [`src/frontend/features/navigation/BranchContext.tsx`](../../features/navigation/BranchContext.tsx.md)
- [`src/frontend/features/navigation/ProviderUsage.tsx`](../../features/navigation/ProviderUsage.tsx.md)
- [`src/frontend/features/navigation/SidebarContext.tsx`](../../features/navigation/SidebarContext.tsx.md)
- [`src/frontend/features/navigation/TabManager.tsx`](../../features/navigation/TabManager.tsx.md)
- [`src/frontend/features/navigation/tabs.ts`](../../features/navigation/tabs.ts.md)
- [`src/frontend/features/notebook/useKernelShutdown.ts`](../../features/notebook/useKernelShutdown.ts.md)
- [`src/frontend/features/pi/PiTab.tsx`](../../features/pi/PiTab.tsx.md)
- [`src/frontend/features/pi/notifications.ts`](../../features/pi/notifications.ts.md)
- [`src/frontend/features/projects/LazyProjectDashboard.ts`](../../features/projects/LazyProjectDashboard.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/hostHandoff.ts`](../../lib/hostHandoff.ts.md)
- [`src/frontend/packages/chat-ui/src/hints.css`](../../packages/chat-ui/src/hints.css.md)
- [`src/frontend/packages/chat-ui/src/hints.ts`](../../packages/chat-ui/src/hints.ts.md)

## Imported by

- [`src/frontend/app/_components/App.tsx`](App.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AppShell`](#interface-AppShell) | function | ×1 | ×1 | Keep project navigation and memory shared while each tab retains its own workspace. | `src/frontend/app/_components/AppShell.tsx:42-211` |

<a id="interface-AppShell"></a>

**`AppShell`** · `src/frontend/app/_components/AppShell.tsx:42-211` · function · ×1 files · ×1 uses

```tsx
export function AppShell()
```

Keep project navigation and memory shared while each tab retains its own workspace.
