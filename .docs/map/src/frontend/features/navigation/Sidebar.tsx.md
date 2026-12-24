# `src/frontend/features/navigation/Sidebar.tsx`

The app sidebar's always mounted frame: the panel, the file mount dialog and what must run while it is collapsed.

The sidebar is collapsed by default, and its content is expensive to load and render. This frame keeps that cost away: the content mounts on the first opening and is hidden, with its effects off, once the panel is shut again. It is rendered once and always reflects the tab in front.

Consumes:
- The closing animation's end reported by the side panel, which decides when the content may be hidden
- The tab in front, handed to the content as a value

Provides:
- A collapsed sidebar that reads nothing for its content and subscribes to nothing for it
- Open folders, scroll position and multi-selection that survive closing and opening in one session
- The once-per-tab-switch retry of failed reads, also while collapsed

Invariants:
- Whatever must work with the sidebar closed lives here, not in the content
- While collapsed the content gets no new props, only the switch to hidden

State:
- Whether the content was never opened, is visible or is hidden

Facts:
- React renders hidden Activity content again on every prop or context change, so the front tab is passed as a prop and re-provided: read as a context it would render the hidden tree on every tab switch
- The content is hidden only after the closing animation, otherwise it vanishes while the card still slides
- The content is hidden instead of unmounted because unmounting loses scroll position and selection and opened no faster
- Focus inside the sidebar is dropped when the front tab changes, otherwise Tab and Space would act on the sidebar instead of the tabs

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/components/ui/ConnectionStatus.tsx`](../../components/ui/ConnectionStatus.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/PanelToggleButton.tsx`](../../components/ui/PanelToggleButton.tsx.md)
- [`src/frontend/components/ui/SidePanel.tsx`](../../components/ui/SidePanel.tsx.md)
- [`src/frontend/components/ui/file-tree/FileTree.tsx`](../../components/ui/file-tree/FileTree.tsx.md)
- [`src/frontend/components/ui/file-tree/useFileTree.ts`](../../components/ui/file-tree/useFileTree.ts.md)
- [`src/frontend/components/ui/file-tree/useInlineRename.ts`](../../components/ui/file-tree/useInlineRename.ts.md)
- [`src/frontend/contexts/ProjectContext.tsx`](../../contexts/ProjectContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/contexts/UndoDeleteContext.tsx`](../../contexts/UndoDeleteContext.tsx.md)
- [`src/frontend/features/memory/MemoryViewerContext.tsx`](../memory/MemoryViewerContext.tsx.md)
- [`src/frontend/features/navigation/ArchiveSelector.tsx`](ArchiveSelector.tsx.md)
- [`src/frontend/features/navigation/BranchContext.tsx`](BranchContext.tsx.md)
- [`src/frontend/features/navigation/ChatBranchPreview.tsx`](ChatBranchPreview.tsx.md)
- [`src/frontend/features/navigation/FileMountPicker.tsx`](FileMountPicker.tsx.md)
- [`src/frontend/features/navigation/ProviderUsage.tsx`](ProviderUsage.tsx.md)
- [`src/frontend/features/navigation/SidebarContext.tsx`](SidebarContext.tsx.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](useCodeMounts.ts.md)
- [`src/frontend/features/navigation/useDeleteChat.ts`](useDeleteChat.ts.md)
- [`src/frontend/features/navigation/useFileRename.ts`](useFileRename.ts.md)
- [`src/frontend/features/navigation/useProjectActions.ts`](useProjectActions.ts.md)
- [`src/frontend/features/navigation/useWorkspaceDocuments.ts`](useWorkspaceDocuments.ts.md)
- [`src/frontend/features/navigation/workspaceTree.ts`](workspaceTree.ts.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](../pi/SessionInbox.tsx.md)
- [`src/frontend/hooks/usePolling.ts`](../../hooks/usePolling.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../lib/settings/deviceSettings.ts.md)

## Imported by

- [`src/frontend/app/_components/AppSidebar.tsx`](../../app/_components/AppSidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Sidebar`](#interface-Sidebar) | function | ×1 | ×1 |  | `src/frontend/features/navigation/Sidebar.tsx:57-187` |

<a id="interface-Sidebar"></a>

**`Sidebar`** · `src/frontend/features/navigation/Sidebar.tsx:57-187` · function · ×1 files · ×1 uses

```tsx
export function Sidebar(props: SidebarProps)
```
