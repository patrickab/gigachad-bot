# `src/frontend/features/navigation`

The desktop app's navigation: the sidebar tree, the open tabs with their switcher and the usage display.

It decides what the user can open and in which tab it appears; the chats, editors and agent views shown there live in other features. `Sidebar.tsx` is the sidebar's always mounted frame. Its content, `SidebarBody.tsx`, mounts with the first opening and rests while the sidebar is collapsed, so what must also work then lives in the frame. The content gathers projects, chats, files and code folders (folders on the backend's disk, with their git worktrees and agent sessions) through its hooks, and `workspaceTree.ts` turns that data into rows without keeping state of its own. The rows are built without reading the tab in front and the ones that tab shows are marked in a step of their own, so a tab switch does not build the tree again (`SidebarBody.tsx`).

Picking a row asks the app shell to show the item, and `TabManager.tsx` places it by the rules in `tabs.ts`: in the tab that already holds it, a tab that has its LaTeX project open, a new tab or the front one. What the rules need to know of each kind of item, such as when two are the same, how it is named and which sidebar row stands for it, is one table in `itemKinds.ts`. Before it replaces what a tab holds, it has the editors there store their unsaved text, and opens beside that tab when they cannot. Open tabs are kept across a reload, per browser tab in a browser and also across restarts in the native app. A tab's content starts when the tab is first in front or previewed in the switcher and then stays mounted until the tab closes or shows another chat, so its work continues in the background, while sidebar and tab switcher exist once for the tab in front. Deleting a chat, project, file or folder mount waits in a shared undo scheduler, and the tree hides the affected rows by their pending key until the backend call has ended; agent sessions and worktrees are deleted without that wait.

## Boundaries

- The tab rules and the item kind table import no components, so they can be tested without UI
- Which repository an agent session belongs to is decided in `features/pi`, not here
- The component that builds the sidebar's tree must not subscribe to the tab in front, else a tab switch builds every row again (`src/frontend/features/navigation/SidebarBody.tsx`)

## Where to change

- Let tabs show a new kind of item: `src/frontend/features/navigation/itemKinds.ts`, `src/frontend/features/navigation/tabs.ts`
- Change which rows the sidebar shows, their order, menus or drag and drop: `src/frontend/features/navigation/workspaceTree.ts`
- Change which rows are marked for the tab in front: `src/frontend/features/navigation/SidebarBody.tsx`, `src/frontend/features/navigation/itemKinds.ts`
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
| [`ClaudeAccounts.tsx`](navigation/ClaudeAccounts.tsx.md)               | The Claude subscriptions in the usage display: switch, add, remove, set API keys and spend limit resets. |
| [`ClaudeApiKeyDialog.tsx`](navigation/ClaudeApiKeyDialog.tsx.md)       | Dialog to enter, replace or remove a Claude account's API key with its monthly credit and renewal day. |
| [`FileMountPicker.tsx`](navigation/FileMountPicker.tsx.md)             | Dialog for adding a folder of the backend's machine to the sidebar, by browsing to it or cloning a git link. |
| [`ProviderUsage.tsx`](navigation/ProviderUsage.tsx.md)                 | Sidebar section showing how much of each AI provider subscription's limits is used, and when they reset. |
| [`Sidebar.tsx`](navigation/Sidebar.tsx.md)                             | The app sidebar's always mounted frame: the panel, what covers the navigation and the file mount dialog. |
| [`SidebarBody.tsx`](navigation/SidebarBody.tsx.md)                     | The open sidebar's content: session inbox, one tree of projects, chats, files and code folders, usage and settings. |
| [`SidebarContext.tsx`](navigation/SidebarContext.tsx.md)               | Shares whether the sidebar is open and how wide it is, with one width per kind of thing it shows. |
| [`SidebarToggleButton.tsx`](navigation/SidebarToggleButton.tsx.md)     | The top bar's button for the left sidebar. An open tool, e.g. memory, hides the navigation: the button then closes the… |
| [`TabManager.tsx`](navigation/TabManager.tsx.md)                       | Owns the app's open tabs: opens, closes, switches and restores them, and decides which tab shows an item. |
| [`TabPicker.tsx`](navigation/TabPicker.tsx.md)                         | The tab switcher opened with Space: searches, previews, switches, opens and closes the open tabs. |
| [`UsageDashboard.tsx`](navigation/UsageDashboard.tsx.md)               | Dashboard of token use and cost over time, by provider, model, day and project. |
| [`formatReset.ts`](navigation/formatReset.ts.md)                       | Writes the minutes until a usage limit resets in their two largest units, such as `2d 5h`. |
| [`itemKinds.ts`](navigation/itemKinds.ts.md)                           | Defines per kind of tab item how it is named, when two are the same, its sidebar row and its performance records. |
| [`tabs.ts`](navigation/tabs.ts.md)                                     | The rules for tabs, free of UI: where an item opens, what moves and deletions do to tabs, and how tabs are restored. |
| [`useArchivedDirectories.ts`](navigation/useArchivedDirectories.ts.md) | Remembers which code folders the user archived out of the sidebar, on this device. |
| [`useCodeMounts.ts`](navigation/useCodeMounts.ts.md)                   | Collects what the sidebar shows about code folders: files, git worktrees, git status, sessions and mode buttons. |
| [`useDeleteChat.ts`](navigation/useDeleteChat.ts.md)                   | Deletes a chat together with all its branches, with time to undo. |
| [`useGitStatus.ts`](navigation/useGitStatus.ts.md)                     | Tells the sidebar which files in mounted folders have uncommitted git changes, and which folders contain them. |
| [`useProjectActions.ts`](navigation/useProjectActions.ts.md)           | Renames, archives and deletes projects from their sidebar rows. |
| [`useWorkspaceDocuments.ts`](navigation/useWorkspaceDocuments.ts.md)   | Lists each project's files and the loose notes for the sidebar, and creates, moves, uploads and deletes them. |
| [`useWorkspaceSwitch.ts`](navigation/useWorkspaceSwitch.ts.md)         | Keeps the previous tab visible while the tab coming to the front cross-fades over it. |
| [`useWorktrees.tsx`](navigation/useWorktrees.tsx.md)                   | Lets the user see, pick, create and remove the git worktrees of a mounted repository in the sidebar. |
| [`workspaceTree.ts`](navigation/workspaceTree.ts.md)                   | Builds the rows of the sidebar's tree: projects with chats, canvases, files and plugins, and code folders with sessions. |

## Imports from

- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/components/ui/file-tree/`](../components/ui/file-tree.md)
- [`src/frontend/components/ui/snap-view/`](../components/ui/snap-view.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/conversation/composer/`](conversation/composer.md)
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
| [`ITEM_KINDS`](navigation/itemKinds.ts.md#interface-ITEM_KINDS) | constant | ×2 | ×2 |  | `src/frontend/features/navigation/itemKinds.ts:57-151` |
| [`useSidebar`](navigation/SidebarContext.tsx.md#interface-useSidebar) | function | ×2 | ×2 |  | `src/frontend/features/navigation/SidebarContext.tsx:135-137` |
| [`BranchProvider`](navigation/BranchContext.tsx.md#interface-BranchProvider) | function | ×1 | ×2 |  | `src/frontend/features/navigation/BranchContext.tsx:40-100` |
| [`ProviderUsagePoll`](navigation/ProviderUsage.tsx.md#interface-ProviderUsagePoll) | function | ×1 | ×1 | Keeps the usage current while the sidebar is open. Mount it once. | `src/frontend/features/navigation/ProviderUsage.tsx:168-173` |
| [`Sidebar`](navigation/Sidebar.tsx.md#interface-Sidebar) | function | ×1 | ×1 | `cover` fills the panel in the content's place, up to its top edge when it brings a bar or ledge of its own… | `src/frontend/features/navigation/Sidebar.tsx:31-59` |
| [`SidebarProvider`](navigation/SidebarContext.tsx.md#interface-SidebarProvider) | function | ×1 | ×2 | While a view has taken the sidebar over, collapsing concerns that view and is not remembered. | `src/frontend/features/navigation/SidebarContext.tsx:85-133` |
| [`SidebarToggleButton`](navigation/SidebarToggleButton.tsx.md#interface-SidebarToggleButton) | function | ×1 | ×1 |  | `src/frontend/features/navigation/SidebarToggleButton.tsx:11-19` |
| [`TabManager`](navigation/TabManager.tsx.md#interface-TabManager) | function | ×1 | ×2 |  | `src/frontend/features/navigation/TabManager.tsx:179-508` |
| [`TabManagerHandle`](navigation/TabManager.tsx.md#interface-TabManagerHandle) | interface | ×1 | ×1 |  | `src/frontend/features/navigation/TabManager.tsx:44-58` |
| [`TabPicker`](navigation/TabPicker.tsx.md#interface-TabPicker) | function | ×1 | ×1 | Closing the tab in front keeps the picker open. | `src/frontend/features/navigation/TabPicker.tsx:114-195` |
| [`TabStripContext`](navigation/tabs.ts.md#interface-TabStripContext) | constant | ×1 | ×1 |  | `src/frontend/features/navigation/tabs.ts:204` |
| [`nextTab`](navigation/tabs.ts.md#interface-nextTab) | function | ×1 | ×2 | A fresh chat tab with `config` over the default tab config. | `src/frontend/features/navigation/tabs.ts:21-23` |
| [`projectOfMovedFile`](navigation/tabs.ts.md#interface-projectOfMovedFile) | function | ×1 | ×1 | The project that stores the file `path`, null for a loose note, `currentSlug` for a file on disk. | `src/frontend/features/navigation/tabs.ts:51-54` |
| [`savedItemId`](navigation/tabs.ts.md#interface-savedItemId) | function | ×1 | ×1 | The id under which `saveOpenDocument` saves the editors of `item` in tab `tabId`: its document's path. A session's path… | `src/frontend/features/navigation/tabs.ts:16-18` |
| [`tabShowingItem`](navigation/tabs.ts.md#interface-tabShowingItem) | function | ×1 | ×2 | The tab that holds the same file, plugin, view or Pi thread as `item`, the active one first. Undefined for items that… | `src/frontend/features/navigation/tabs.ts:92-98` |
| [`useBranchActions`](navigation/BranchContext.tsx.md#interface-useBranchActions) | function | ×1 | ×1 |  | `src/frontend/features/navigation/BranchContext.tsx:106-108` |

**`ITEM_KINDS`** · `src/frontend/features/navigation/itemKinds.ts:57-151` · constant · ×2 files · ×2 uses

```ts
export const ITEM_KINDS: Record<WorkspaceItem["kind"], ItemKind>
```

**`useSidebar`** · `src/frontend/features/navigation/SidebarContext.tsx:135-137` · function · ×2 files · ×2 uses

```tsx
export function useSidebar()
```

**`BranchProvider`** · `src/frontend/features/navigation/BranchContext.tsx:40-100` · function · ×1 files · ×2 uses

```tsx
export function BranchProvider({ onFileClick, onHistoriesMoved, children }: {
  onFileClick: (file: string, qaIndex?: number) => void
  onHistoriesMoved?: (newPathByOldPath: ReadonlyMap<string, string>) => void
  children: ReactNode
})
```

**`ProviderUsagePoll`** · `src/frontend/features/navigation/ProviderUsage.tsx:168-173` · function · ×1 files · ×1 uses

```tsx
export function ProviderUsagePoll()
```

Keeps the usage current while the sidebar is open. Mount it once.

**`Sidebar`** · `src/frontend/features/navigation/Sidebar.tsx:31-59` · function · ×1 files · ×1 uses

```tsx
export function Sidebar({ cover, coverHasHead = false, ...props }: SidebarBodyProps & { cover?: ReactNode; coverHasHead?: boolean })
```

`cover` fills the panel in the content's place, up to its top edge when it brings a bar or ledge of its own (`coverHasHead`).

**`SidebarProvider`** · `src/frontend/features/navigation/SidebarContext.tsx:85-133` · function · ×1 files · ×2 uses

```tsx
export function SidebarProvider({ children }: { children: ReactNode })
```

While a view has taken the sidebar over, collapsing concerns that view and is not remembered.

**`SidebarToggleButton`** · `src/frontend/features/navigation/SidebarToggleButton.tsx:11-19` · function · ×1 files · ×1 uses

```tsx
export function SidebarToggleButton()
```

**`TabManager`** · `src/frontend/features/navigation/TabManager.tsx:179-508` · function · ×1 files · ×2 uses

```tsx
export function TabManager({ children, chrome, busyTabs = "", isReplyStreaming, onTabsChange, onCloseTab, onActiveTabChange, onTabsRestored, defaultConfig = DEFAULT_TAB_CONFIG, saveUnsavedText, ref }: TabManagerProps)
```

**`TabManagerHandle`** · `src/frontend/features/navigation/TabManager.tsx:44-58` · interface · ×1 files · ×1 uses

```tsx
export interface TabManagerHandle
```

**`TabPicker`** · `src/frontend/features/navigation/TabPicker.tsx:114-195` · function · ×1 files · ×1 uses

```tsx
export function TabPicker()
```

Closing the tab in front keeps the picker open.

**`TabStripContext`** · `src/frontend/features/navigation/tabs.ts:204` · constant · ×1 files · ×1 uses

```ts
export const TabStripContext
```

**`nextTab`** · `src/frontend/features/navigation/tabs.ts:21-23` · function · ×1 files · ×2 uses

```ts
export function nextTab(config?: Partial<TabConfig>): Tab
```

A fresh chat tab with `config` over the default tab config.

**`projectOfMovedFile`** · `src/frontend/features/navigation/tabs.ts:51-54` · function · ×1 files · ×1 uses

```ts
export function projectOfMovedFile(path: string, currentSlug: string | null): string | null
```

The project that stores the file `path`, null for a loose note, `currentSlug` for a file on disk.

**`savedItemId`** · `src/frontend/features/navigation/tabs.ts:16-18` · function · ×1 files · ×1 uses

```ts
export function savedItemId(tabId: string, item: WorkspaceItem): string
```

The id under which `saveOpenDocument` saves the editors of `item` in tab `tabId`: its document's path. A session's path is only its repository, which other tabs show too, so it has an id of its tab's own.

**`tabShowingItem`** · `src/frontend/features/navigation/tabs.ts:92-98` · function · ×1 files · ×2 uses

```ts
export function tabShowingItem(tabs: Tab[], item: WorkspaceItem, activeId: string): Tab | undefined
```

The tab that holds the same file, plugin, view or Pi thread as `item`, the active one first. Undefined for items that may open twice.

**`useBranchActions`** · `src/frontend/features/navigation/BranchContext.tsx:106-108` · function · ×1 files · ×1 uses

```tsx
export function useBranchActions()
```
