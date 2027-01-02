# `src/frontend/app/_components/AppSidebar.tsx`

Connects the app's one sidebar to the tab in front, kept apart from the chat so streaming never re-renders it.

It gathers what the sidebar and its settings menu need from the front tab, the settings and the shared prompt list. It also decides what covers the navigation: a view docked in the sidebar, or the content of a view in front that has taken the sidebar over.

Consumes:
- The tab context, which in the app's frame means the tab in front
- The shared prompt list of the data layer
- The Neovim setting and the user's host access
- The view docked in the sidebar, and the claim of a view that takes the sidebar over
- The shell's actions for opening and for saving and following a project rename, passed through to the sidebar

Provides:
- A sidebar memoized in this wrapper, so it re-renders when the front tab changes, not with another tab's changes
- The Markdown workbench is offered with host access, the LaTeX workbench only with Neovim enabled as well
- A takeover shows above a docked view only while its claim is covering
- The session inbox stays above a docked view whose kind keeps it, and a session picked there is followed by the factory's mode

Invariants:
- The callbacks among the props stay stable across a streaming reply: the memoization depends on it

Facts:
- A docked view stays mounted, only hidden, while a takeover covers it
- The inbox above a docked view is mounted only while in sight (host access, sidebar open, no takeover), since it polls
- The memo sits here and not on the sidebar itself because of stale `useEffectEvent` closures in React 19.2, as its header comment says
- A chat reveal marks a question only when it belongs to the front tab's chat

## Directory

- [`src/frontend/app/_components/`](../_components.md)

## Imports

- [`src/frontend/components/ui/SidebarTakeover.tsx`](../../components/ui/SidebarTakeover.tsx.md)
- [`src/frontend/components/ui/snap-view/SidebarView.tsx`](../../components/ui/snap-view/SidebarView.tsx.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](../../components/ui/snap-view/defineSnapView.ts.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](../../components/ui/snap-view/sidebarTools.ts.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/chat/ChatContainer.tsx`](../../features/chat/ChatContainer.tsx.md)
- [`src/frontend/features/chat/useEnabledTools.ts`](../../features/chat/useEnabledTools.ts.md)
- [`src/frontend/features/navigation/Sidebar.tsx`](../../features/navigation/Sidebar.tsx.md)
- [`src/frontend/features/navigation/SidebarContext.tsx`](../../features/navigation/SidebarContext.tsx.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](../../features/pi/SessionInbox.tsx.md)
- [`src/frontend/features/pi/factory/snapFactoryView.tsx`](../../features/pi/factory/snapFactoryView.tsx.md)
- [`src/frontend/features/settings/LazySettings.ts`](../../features/settings/LazySettings.ts.md)
- [`src/frontend/features/settings/SettingsMenu.tsx`](../../features/settings/SettingsMenu.tsx.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/workbench.ts`](../../lib/domain/workbench.ts.md)

## Imported by

- [`src/frontend/app/_components/AppChrome.tsx`](AppChrome.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AppSidebar`](#interface-AppSidebar) | constant | ×1 | ×1 | Takes only stable callbacks and stores the chat stream never touches, so streamed tokens do not re-render navigation | `src/frontend/app/_components/AppSidebar.tsx:39-84` |

<a id="interface-AppSidebar"></a>

**`AppSidebar`** · `src/frontend/app/_components/AppSidebar.tsx:39-84` · constant · ×1 files · ×1 uses

```tsx
export const AppSidebar
```

Takes only stable callbacks and stores the chat stream never touches, so streamed tokens do not re-render navigation
