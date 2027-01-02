# `src/frontend/features/navigation/SidebarBody.tsx`

The open sidebar's content: session inbox, one tree of projects, chats, files and code folders, usage and settings.

It gathers the data and actions of projects, chats, documents and mounted code folders and hands them to the tree builder, which turns them into rows. Picking a row asks the app shell to show the item in a tab. The rows of what the tab in front shows are marked in a separate step, so that switching tabs neither gathers the data nor renders the other rows again.

Consumes:
- The tab in front, for highlighting rows and the branches of its chat
- The per-kind table of tab items, which names the row that stands for a shown item
- Branch, project and undo-delete contexts
- Host access, which gates the session inbox, plugins and adding file mounts
- The setting whether sessions show in the tree
- The shell's save of a project's open documents, run before a project rename, and its follow-up once the project's slug changed

Provides:
- Requests to open items, start chats and select projects through the shell's callbacks
- The session inbox above the tree
- The archive list over projects and code directories, routing a restore by its `project:` or `directory:` key prefix

Invariants:
- Tree ids starting with `/`, which are folders on disk and their Sessions sections, use their own expansion store; all other ids use the workspace tree store
- The component that builds the rows must not subscribe to the tab in front: a tab switch would build every row again. What acts on the front tab reads it when it acts
- A kind of tab item gets its row marked only if its `sidebarRow` in the per-kind table returns the id the tree gives that row

State:
- Expanded rows are stored per device in two stores: workspace rows and folders on disk

Facts:
- Its effects end when the panel is shut and run again with every opening, so an effect that must run while the sidebar is closed does not belong here
- The tree is one element memoised on its props, so the callbacks it takes have to be stable; the revealed question of the chat in front reaches it through a context, since it changes with the tab
- Every hook's data is read in the one tree component, so a list that changes identity builds and renders all rows again
- A chat's row is not marked while one of its questions is revealed
- Plugins are polled every 10 seconds, because agents write them as folders on disk that no change event reports

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/components/ui/ConnectionStatus.tsx`](../../components/ui/ConnectionStatus.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/SidePanel.tsx`](../../components/ui/SidePanel.tsx.md)
- [`src/frontend/components/ui/file-tree/FileTree.tsx`](../../components/ui/file-tree/FileTree.tsx.md)
- [`src/frontend/components/ui/file-tree/useFileTree.ts`](../../components/ui/file-tree/useFileTree.ts.md)
- [`src/frontend/components/ui/file-tree/useInlineRename.ts`](../../components/ui/file-tree/useInlineRename.ts.md)
- [`src/frontend/contexts/ProjectContext.tsx`](../../contexts/ProjectContext.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/contexts/UndoDeleteContext.tsx`](../../contexts/UndoDeleteContext.tsx.md)
- [`src/frontend/contexts/useShowsSessions.ts`](../../contexts/useShowsSessions.ts.md)
- [`src/frontend/features/navigation/ArchiveSelector.tsx`](ArchiveSelector.tsx.md)
- [`src/frontend/features/navigation/BranchContext.tsx`](BranchContext.tsx.md)
- [`src/frontend/features/navigation/ChatBranchPreview.tsx`](ChatBranchPreview.tsx.md)
- [`src/frontend/features/navigation/ProviderUsage.tsx`](ProviderUsage.tsx.md)
- [`src/frontend/features/navigation/itemKinds.ts`](itemKinds.ts.md)
- [`src/frontend/features/navigation/useCodeMounts.ts`](useCodeMounts.ts.md)
- [`src/frontend/features/navigation/useDeleteChat.ts`](useDeleteChat.ts.md)
- [`src/frontend/features/navigation/useProjectActions.ts`](useProjectActions.ts.md)
- [`src/frontend/features/navigation/useWorkspaceDocuments.ts`](useWorkspaceDocuments.ts.md)
- [`src/frontend/features/navigation/workspaceTree.ts`](workspaceTree.ts.md)
- [`src/frontend/features/pi/SessionInbox.tsx`](../pi/SessionInbox.tsx.md)
- [`src/frontend/features/pi/usePiSidebar.tsx`](../pi/usePiSidebar.tsx.md)
- [`src/frontend/hooks/usePolling.ts`](../../hooks/usePolling.ts.md)
- [`src/frontend/hooks/useResource.ts`](../../hooks/useResource.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/workbench.ts`](../../lib/domain/workbench.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../lib/settings/deviceSettings.ts.md)

## Imported by

- [`src/frontend/features/navigation/Sidebar.tsx`](Sidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SidebarBody`](#interface-SidebarBody) | function | ×1 | ×2 |  | `src/frontend/features/navigation/SidebarBody.tsx:63-80` |
| [`SidebarBodyProps`](#interface-SidebarBodyProps) | interface | ×1 | ×1 |  | `src/frontend/features/navigation/SidebarBody.tsx:49-58` |

<a id="interface-SidebarBody"></a>

**`SidebarBody`** · `src/frontend/features/navigation/SidebarBody.tsx:63-80` · function · ×1 files · ×2 uses

```tsx
export function SidebarBody({ onProjectSelect, saveProjectDocuments, onProjectRenamed, onNewChat, workbenches, onItemOpen, onAddFileMount, renderSettings, activeQaIndex }: SidebarBodyProps & { onAddFileMount: () => void })
```

<a id="interface-SidebarBodyProps"></a>

**`SidebarBodyProps`** · `src/frontend/features/navigation/SidebarBody.tsx:49-58` · interface · ×1 files · ×1 uses

```tsx
export interface SidebarBodyProps extends ProjectRenameHandlers
```
