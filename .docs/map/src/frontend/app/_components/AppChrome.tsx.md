# `src/frontend/app/_components/AppChrome.tsx`

The frame shown once around all tabs: the sidebar, the pickers, the prompt editor, the store and the machines window.

These parts belong to the app rather than to one tab, so they stay open over every tab. The app shell gives it the tab stack as children and the actions for opening chats, projects and items.

Consumes:
- Navigation actions from the app shell
- The last chat reveal, which marks a question in the sidebar's branch rows

Provides:
- One sidebar and one set of pickers for the whole app
- Clipping of the page: surfaces that run under the sidebar reach left of the tab stack and are cut off here

State:
- Whether the prompt editor, the store and the machines window are open, in component state

Facts:
- The sidebar and the overlays have separate error boundaries, so a crash in one leaves the tabs and the other working
- The prompt editor, the store and the machines window are mounted only while open

## Directory

- [`src/frontend/app/_components/`](../_components.md)

## Imports

- [`src/frontend/app/_components/AppSidebar.tsx`](AppSidebar.tsx.md)
- [`src/frontend/components/ui/ErrorBoundary.tsx`](../../components/ui/ErrorBoundary.tsx.md)
- [`src/frontend/components/ui/SidePanel.tsx`](../../components/ui/SidePanel.tsx.md)
- [`src/frontend/components/ui/center.ts`](../../components/ui/center.ts.md)
- [`src/frontend/components/ui/snap-view/ModeKeys.tsx`](../../components/ui/snap-view/ModeKeys.tsx.md)
- [`src/frontend/components/ui/snap-view/sidebarTools.ts`](../../components/ui/snap-view/sidebarTools.ts.md)
- [`src/frontend/contexts/ProjectContext.tsx`](../../contexts/ProjectContext.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/chat/ChatContainer.tsx`](../../features/chat/ChatContainer.tsx.md)
- [`src/frontend/features/chat/ChatPicker.tsx`](../../features/chat/ChatPicker.tsx.md)
- [`src/frontend/features/navigation/SidebarContext.tsx`](../../features/navigation/SidebarContext.tsx.md)
- [`src/frontend/features/navigation/TabPicker.tsx`](../../features/navigation/TabPicker.tsx.md)
- [`src/frontend/features/pi/PiSessionPicker.tsx`](../../features/pi/PiSessionPicker.tsx.md)
- [`src/frontend/features/settings/LazySettings.ts`](../../features/settings/LazySettings.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](AppShell.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AppChrome`](#interface-AppChrome) | function | ×1 | ×2 |  | `src/frontend/app/_components/AppChrome.tsx:32-78` |

<a id="interface-AppChrome"></a>

**`AppChrome`** · `src/frontend/app/_components/AppChrome.tsx:32-78` · function · ×1 files · ×2 uses

```tsx
export function AppChrome({ onOpenChat, onOpenProject, onProjectRenamed, onNewChat, onOpenItem, reveal, children }: AppChromeProps)
```
