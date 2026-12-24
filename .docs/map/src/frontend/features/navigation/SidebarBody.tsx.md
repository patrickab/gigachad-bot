# `src/frontend/features/navigation/SidebarBody.tsx`

The open sidebar's content: one tree of projects, chats, files and code folders, plus agent sessions, usage, settings.

It gathers the data and actions of projects, chats, documents and mounted code folders and hands them to the tree builder, which turns them into rows. Picking a row asks the app shell to show the item in a tab. The sidebar's frame mounts it on the first opening and turns its effects off while the panel is shut.

Consumes:
- The tab in front, for highlighting rows and for replacing a canvas that was moved away
- Branch, project, undo-delete and memory viewer contexts
- Host access, which gates the memory button, session inbox, plugins and adding file mounts

Provides:
- Requests to open items, start chats and select projects through the shell's callbacks
- The archive list over projects and code directories, routing a restore by its `project:` or `directory:` key prefix

Invariants:
- Tree ids starting with `/`, which are folders on disk and their Sessions sections, use their own expansion store; all other ids use the workspace tree store

State:
- Expanded rows are stored per device in two stores: workspace rows and folders on disk

Facts:
- Every effect here runs again with each opening, so an effect that must run while the sidebar is closed does not belong here
- Every hook's data is read in the one component, so any list that changes identity rebuilds and re-renders all rows
- Plugins are polled every 10 seconds, because agents write them as folders on disk that no change event reports
- Opening a stored file in the workbench moves it to disk, so a rename looks the file up by name when the row's path is gone
- Moving the canvas on screen to another project shows a scratch canvas, one hidden behind the tab's chat is just dropped; deleting a canvas closes the tab showing it once the backend reports it removed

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

- [`src/frontend/features/navigation/Sidebar.tsx`](Sidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SidebarBody`](#interface-SidebarBody) | function | ×1 | ×2 |  | `src/frontend/features/navigation/SidebarBody.tsx:58-177` |
| [`SidebarBodyProps`](#interface-SidebarBodyProps) | interface | ×1 | ×1 |  | `src/frontend/features/navigation/SidebarBody.tsx:45-56` |

<a id="interface-SidebarBody"></a>

**`SidebarBody`** · `src/frontend/features/navigation/SidebarBody.tsx:58-177` · function · ×1 files · ×2 uses

```tsx
export function SidebarBody({ onAddFileMount, ...props }: SidebarBodyProps & { onAddFileMount: () => void })
```

<a id="interface-SidebarBodyProps"></a>

**`SidebarBodyProps`** · `src/frontend/features/navigation/SidebarBody.tsx:45-56` · interface · ×1 files · ×1 uses

```tsx
export interface SidebarBodyProps
```
