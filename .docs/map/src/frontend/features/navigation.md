# `src/frontend/features/navigation`

The desktop app's navigation: the sidebar tree, the open tabs with their switcher and the usage display.

It decides what the user can open and in which tab it appears; the chats, editors and agent views shown there live in other features. `Sidebar.tsx` is the sidebar's always mounted frame. Its content, `SidebarBody.tsx`, starts with the first opening and rests while the sidebar is collapsed, so a collapsed sidebar loads nothing for it. The content gathers projects, chats, files and code folders (folders on the backend's disk, with their git worktrees and agent sessions) through its hooks, and `workspaceTree.ts` turns that data into rows without keeping state of its own. Picking a row asks the app shell to show the item, and `TabManager.tsx` places it by the rules in `tabs.ts` and `itemKinds.ts`: in the tab that already holds it, a tab that has its LaTeX project open, a new tab or the front one. Open tabs are kept in the browser's session storage and survive a reload. A tab's content starts when the tab is first in front or previewed in the switcher and then stays mounted until the tab closes or shows another chat, so its work continues in the background, while sidebar and tab switcher exist once for the tab in front. Deleting a chat, project, file or folder mount waits in a shared undo scheduler, and the tree hides the affected rows by their pending key until the backend call has ended; agent sessions and worktrees are deleted without that wait.

## Boundaries

- The tab rules and the item kind table import no components, so they can be tested without UI
- Which repository an agent session belongs to is decided in `features/pi`, not here

## Where to change

- Let tabs show a new kind of item: `src/frontend/features/navigation/itemKinds.ts`, `src/frontend/features/navigation/tabs.ts`
- Change which rows the sidebar shows, their order, menus or drag and drop: `src/frontend/features/navigation/workspaceTree.ts`
- Change what the sidebar does while it is collapsed: `src/frontend/features/navigation/Sidebar.tsx`
- Change what happens to open tabs when a file is renamed, moved or deleted: `src/frontend/features/navigation/TabManager.tsx`, `src/frontend/features/navigation/tabs.ts`
- Change how often provider limits are refreshed: `src/frontend/features/navigation/ProviderUsage.tsx`

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                                   | Description |
| ---------------------------------------------------------------------- | --- |
| [`ArchiveSelector.tsx`](navigation/ArchiveSelector.tsx.md)             | Sidebar header popover that lists projects and directories and restores archived ones. |
| [`BranchContext.tsx`](navigation/BranchContext.tsx.md)                 | Shares the saved chats, how they branch from each other, and the actions that branch, merge, move and delete them. |
| [`ChatBranchPreview.tsx`](navigation/ChatBranchPreview.tsx.md)         | Draws the branch tree of the open chat above its sidebar row, with merge and delete per branch. |
| [`ClaudeAccounts.tsx`](navigation/ClaudeAccounts.tsx.md)               | The Claude subscriptions of the usage section: a list of which one Pi uses (and so is billed), switching to another,… |
| [`ClaudeApiKeyDialog.tsx`](navigation/ClaudeApiKeyDialog.tsx.md)       | The API key of one Claude account: entering, replacing and removing it. The stored key itself never comes back. |
| [`FileMountPicker.tsx`](navigation/FileMountPicker.tsx.md)             | Dialog for adding a folder of the backend's machine to the sidebar, by browsing to it or cloning a git link. |
| [`ProviderUsage.tsx`](navigation/ProviderUsage.tsx.md)                 | Sidebar section showing how much of each AI provider subscription's limits is used, and when they reset. |
| [`Sidebar.tsx`](navigation/Sidebar.tsx.md)                             | The app sidebar's always mounted frame: the panel, the file mount dialog and what must run while it is collapsed. |
| [`SidebarBody.tsx`](navigation/SidebarBody.tsx.md)                     | The open sidebar's content: one tree of projects, chats, files and code folders, plus agent sessions, usage, settings. |
| [`SidebarContext.tsx`](navigation/SidebarContext.tsx.md)               | Shares whether the sidebar is open and how wide it is, remembered on this device. |
| [`TabManager.tsx`](navigation/TabManager.tsx.md)                       | Owns the app's open tabs: opens, closes, switches and restores them, and decides which tab shows an item. |
| [`TabPicker.tsx`](navigation/TabPicker.tsx.md)                         | The tab switcher opened with Space: searches, previews, switches, opens and closes the open tabs. |
| [`UsageDashboard.tsx`](navigation/UsageDashboard.tsx.md)               | Dashboard of token use and cost over time, by provider, model, day and project. |
| [`formatReset.ts`](navigation/formatReset.ts.md)                       | Minutes until a limit resets or a reset expires, as the two largest units. |
| [`itemKinds.ts`](navigation/itemKinds.ts.md)                           | Defines, for each kind of thing a tab can show, how it is named and whether it counts as an open file. |
| [`tabs.ts`](navigation/tabs.ts.md)                                     | The rules for tabs, free of UI: where an item opens, what moves and deletions do to tabs, and how tabs are restored. |
| [`useArchivedDirectories.ts`](navigation/useArchivedDirectories.ts.md) | Remembers which code folders the user archived out of the sidebar, on this device. |
| [`useCodeMounts.ts`](navigation/useCodeMounts.ts.md)                   | Collects what the sidebar shows about code folders: files, git worktrees, git status and agent sessions. |
| [`useDeleteChat.ts`](navigation/useDeleteChat.ts.md)                   | Deletes a chat together with all its branches, with time to undo. |
| [`useFileRename.ts`](navigation/useFileRename.ts.md)                   | Renames a file from its sidebar row, whether it belongs to a project or lies in a mounted folder. |
| [`useGitStatus.ts`](navigation/useGitStatus.ts.md)                     | Tells the sidebar which files in mounted folders have uncommitted git changes, and which folders contain them. |
| [`useProjectActions.ts`](navigation/useProjectActions.ts.md)           | Renames, archives and deletes projects from their sidebar rows. |
| [`useWorkspaceDocuments.ts`](navigation/useWorkspaceDocuments.ts.md)   | Lists each project's files and the loose notes for the sidebar, and creates, moves, uploads and deletes them. |
| [`useWorkspaceSwitch.ts`](navigation/useWorkspaceSwitch.ts.md)         | Tracks which tab is in front and keeps the previous one visible while the two cross-fade. |
| [`useWorktrees.tsx`](navigation/useWorktrees.tsx.md)                   | Lets the user see, pick, create and remove the git worktrees of a mounted repository in the sidebar. |
| [`workspaceTree.ts`](navigation/workspaceTree.ts.md)                   | Builds the rows of the sidebar's tree: projects with chats, canvases, files and plugins, and code folders with sessions. |

## Imports from

- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/components/ui/file-tree/`](../components/ui/file-tree.md)
- [`src/frontend/components/ui/snap-view/`](../components/ui/snap-view.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/factory/`](factory.md)
- [`src/frontend/features/pi/`](pi.md)
- [`src/frontend/features/sign-in/`](sign-in.md)
- [`src/frontend/features/threads/`](threads.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
- [`src/frontend/lib/perf/`](../lib/perf.md)
- [`src/frontend/lib/platform/`](../lib/platform.md)
- [`src/frontend/lib/settings/`](../lib/settings.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useSidebar`](navigation/SidebarContext.tsx.md#interface-useSidebar) | function | ×2 | ×2 |  | `src/frontend/features/navigation/SidebarContext.tsx:43-45` |
| [`BranchProvider`](navigation/BranchContext.tsx.md#interface-BranchProvider) | function | ×1 | ×2 | Owns chat history list and branch metadata. | `src/frontend/features/navigation/BranchContext.tsx:42-106` |
| [`ITEM_KINDS`](navigation/itemKinds.ts.md#interface-ITEM_KINDS) | constant | ×1 | ×1 |  | `src/frontend/features/navigation/itemKinds.ts:37-101` |
| [`ProviderUsagePoll`](navigation/ProviderUsage.tsx.md#interface-ProviderUsagePoll) | function | ×1 | ×1 | Read the usage at once and every five minutes while the sidebar is open, for every tab at once. The app shell mounts it… | `src/frontend/features/navigation/ProviderUsage.tsx:121-126` |
| [`Sidebar`](navigation/Sidebar.tsx.md#interface-Sidebar) | function | ×1 | ×1 |  | `src/frontend/features/navigation/Sidebar.tsx:39-68` |
| [`SidebarProvider`](navigation/SidebarContext.tsx.md#interface-SidebarProvider) | function | ×1 | ×2 | Owns the sidebar collapsed flag, closed by default, and its width, shared by every tab and remembered on this device.… | `src/frontend/features/navigation/SidebarContext.tsx:23-41` |
| [`TabManager`](navigation/TabManager.tsx.md#interface-TabManager) | function | ×1 | ×2 |  | `src/frontend/features/navigation/TabManager.tsx:203-498` |
| [`TabManagerHandle`](navigation/TabManager.tsx.md#interface-TabManagerHandle) | interface | ×1 | ×1 |  | `src/frontend/features/navigation/TabManager.tsx:42-56` |
| [`TabPicker`](navigation/TabPicker.tsx.md#interface-TabPicker) | function | ×1 | ×1 | Picker over every open tab, opened by Space: most recently active first, the highlight starting on the tab in front,… | `src/frontend/features/navigation/TabPicker.tsx:106-195` |
| [`TabStripContext`](navigation/tabs.ts.md#interface-TabStripContext) | constant | ×1 | ×1 |  | `src/frontend/features/navigation/tabs.ts:220` |
| [`nextTab`](navigation/tabs.ts.md#interface-nextTab) | function | ×1 | ×2 | A fresh chat tab with `config` over the default tab config. | `src/frontend/features/navigation/tabs.ts:13-15` |
| [`projectOfMovedFile`](navigation/tabs.ts.md#interface-projectOfMovedFile) | function | ×1 | ×1 | The project that stores the file `path`, null for a loose note. A file on disk names none and stays in `currentSlug`. | `src/frontend/features/navigation/tabs.ts:43-46` |
| [`tabShowingItem`](navigation/tabs.ts.md#interface-tabShowingItem) | function | ×1 | ×2 | The tab already showing file, plugin or Pi thread `item`, the active one first: opening it again switches there instead… | `src/frontend/features/navigation/tabs.ts:96-104` |
| [`useBranchActions`](navigation/BranchContext.tsx.md#interface-useBranchActions) | function | ×1 | ×1 |  | `src/frontend/features/navigation/BranchContext.tsx:112-114` |

**`useSidebar`** · `src/frontend/features/navigation/SidebarContext.tsx:43-45` · function · ×2 files · ×2 uses

```tsx
export function useSidebar()
```

**`BranchProvider`** · `src/frontend/features/navigation/BranchContext.tsx:42-106` · function · ×1 files · ×2 uses

```tsx
export function BranchProvider({ onFileClick, onHistoriesMoved, children }: {
  onFileClick: (file: string, qaIndex?: number) => void
  onHistoriesMoved?: (moves: ReadonlyMap<string, string>) => void
  children: ReactNode
})
```

Owns chat history list and branch metadata.

**`ITEM_KINDS`** · `src/frontend/features/navigation/itemKinds.ts:37-101` · constant · ×1 files · ×1 uses

```ts
export const ITEM_KINDS: Record<WorkspaceItem["kind"], ItemKind>
```

**`ProviderUsagePoll`** · `src/frontend/features/navigation/ProviderUsage.tsx:121-126` · function · ×1 files · ×1 uses

```tsx
export function ProviderUsagePoll()
```

Read the usage at once and every five minutes while the sidebar is open, for every tab at once. The app shell mounts it once.

**`Sidebar`** · `src/frontend/features/navigation/Sidebar.tsx:39-68` · function · ×1 files · ×1 uses

```tsx
export function Sidebar({ cover, coverHasHead = false, ...props }: SidebarBodyProps & { cover?: ReactNode; coverHasHead?: boolean })
```

**`SidebarProvider`** · `src/frontend/features/navigation/SidebarContext.tsx:23-41` · function · ×1 files · ×2 uses

```tsx
export function SidebarProvider({ children }: { children: ReactNode })
```

Owns the sidebar collapsed flag, closed by default, and its width, shared by every tab and remembered on this device.
While a view has taken the sidebar over, open or shut is that view's and nothing of it is remembered.

**`TabManager`** · `src/frontend/features/navigation/TabManager.tsx:203-498` · function · ×1 files · ×2 uses

```tsx
export function TabManager({ children, chrome, busyTabs = "", onTabsChange, onCloseTab, onActiveTabChange, defaultConfig = DEFAULT_TAB_CONFIG, ref }: TabManagerProps)
```

**`TabManagerHandle`** · `src/frontend/features/navigation/TabManager.tsx:42-56` · interface · ×1 files · ×1 uses

```tsx
export interface TabManagerHandle
```

**`TabPicker`** · `src/frontend/features/navigation/TabPicker.tsx:106-195` · function · ×1 files · ×1 uses

```tsx
export function TabPicker()
```

Picker over every open tab, opened by Space: most recently active first, the highlight starting on the tab in front, the highlighted background tab shown live in the preview window. Closing the front tab leaves the start page in its place and keeps the picker open.

**`TabStripContext`** · `src/frontend/features/navigation/tabs.ts:220` · constant · ×1 files · ×1 uses

```ts
export const TabStripContext
```

**`nextTab`** · `src/frontend/features/navigation/tabs.ts:13-15` · function · ×1 files · ×2 uses

```ts
export function nextTab(config?: Partial<TabConfig>): Tab
```

A fresh chat tab with `config` over the default tab config.

**`projectOfMovedFile`** · `src/frontend/features/navigation/tabs.ts:43-46` · function · ×1 files · ×1 uses

```ts
export function projectOfMovedFile(path: string, currentSlug: string | null): string | null
```

The project that stores the file `path`, null for a loose note. A file on disk names none and stays in `currentSlug`.

**`tabShowingItem`** · `src/frontend/features/navigation/tabs.ts:96-104` · function · ×1 files · ×2 uses

```ts
export function tabShowingItem(tabs: Tab[], item: WorkspaceItem, activeId: string): Tab | undefined
```

The tab already showing file, plugin or Pi thread `item`, the active one first: opening it again switches there instead of duplicating it. Reads the held item, shown or not.

**`useBranchActions`** · `src/frontend/features/navigation/BranchContext.tsx:112-114` · function · ×1 files · ×1 uses

```tsx
export function useBranchActions()
```
