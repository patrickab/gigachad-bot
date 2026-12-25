# `src/frontend/features/navigation`

The desktop app's navigation: the sidebar tree, the open tabs with their switcher, the top bar and the usage display.

It decides what the user can open and in which tab it appears; the chats, editors and agent views shown there live in other features. `Sidebar.tsx` is the sidebar's always mounted frame. Its content, `SidebarBody.tsx`, starts with the first opening and rests while the sidebar is collapsed, so a collapsed sidebar loads nothing for it. The content gathers projects, chats, files and code folders (folders on the backend's disk, with their git worktrees and agent sessions) through its hooks, and `workspaceTree.ts` turns that data into rows without keeping state of its own. Picking a row asks the app shell to show the item, and `TabManager.tsx` places it by the rules in `tabs.ts` and `itemKinds.ts`: in the tab that already holds it, a tab that has its LaTeX project open, a new tab or the front one. Open tabs are kept in the browser's session storage and survive a reload. A tab's content starts when the tab is first in front or previewed in the switcher and then stays mounted until the tab closes or shows another chat, so its work continues in the background, while sidebar and tab switcher exist once for the tab in front. Each tab's content has a top bar of its own, and the view in the tab puts its controls into it through named slots. Deleting a chat, project, file or folder mount waits in a shared undo scheduler, and the tree hides the affected rows by their pending key until the backend call has ended; agent sessions and worktrees are deleted without that wait.

## Boundaries

- The tab rules and the item kind table import no components, so they can be tested without UI
- Which repository an agent session belongs to is decided in `features/pi`, not here
- Editors, conversations, the workbench and the factory views use the top bar and its slots from here to place their controls

## Where to change

- Let tabs show a new kind of item: `src/frontend/features/navigation/itemKinds.ts`, `src/frontend/features/navigation/tabs.ts`
- Change which rows the sidebar shows, their order, menus or drag and drop: `src/frontend/features/navigation/workspaceTree.ts`
- Change what the sidebar does while it is collapsed: `src/frontend/features/navigation/Sidebar.tsx`
- Change what happens to open tabs when a file is renamed, moved or deleted: `src/frontend/features/navigation/TabManager.tsx`, `src/frontend/features/navigation/tabs.ts`
- Give a view a new place for its controls in the top bar: `src/frontend/features/navigation/TopBar.tsx`, `src/frontend/features/navigation/TopBarSlots.tsx`
- Change how often provider limits are refreshed: `src/frontend/features/navigation/ProviderUsage.tsx`

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                                   | Description |
| ---------------------------------------------------------------------- | --- |
| [`ArchiveSelector.tsx`](navigation/ArchiveSelector.tsx.md)             | Sidebar header popover that lists projects and directories and restores archived ones. |
| [`BranchContext.tsx`](navigation/BranchContext.tsx.md)                 | Shares the saved chats, how they branch from each other, and the actions that branch, merge, move and delete them. |
| [`ChatBranchPreview.tsx`](navigation/ChatBranchPreview.tsx.md)         | Draws the branch tree of the open chat above its sidebar row, with merge and delete per branch. |
| [`FileMountPicker.tsx`](navigation/FileMountPicker.tsx.md)             | Dialog for adding a folder of the backend's machine to the sidebar, by browsing to it or cloning a git link. |
| [`ProviderUsage.tsx`](navigation/ProviderUsage.tsx.md)                 | Sidebar section showing how much of each AI provider subscription's limits is used, and when they reset. |
| [`Sidebar.tsx`](navigation/Sidebar.tsx.md)                             | The app sidebar's always mounted frame: the panel, the file mount dialog and what must run while it is collapsed. |
| [`SidebarBody.tsx`](navigation/SidebarBody.tsx.md)                     | The open sidebar's content: one tree of projects, chats, files and code folders, plus agent sessions, usage, settings. |
| [`SidebarContext.tsx`](navigation/SidebarContext.tsx.md)               | Shares whether the sidebar is open and how wide it is, remembered on this device. |
| [`TabManager.tsx`](navigation/TabManager.tsx.md)                       | Owns the app's open tabs: opens, closes, switches and restores them, and decides which tab shows an item. |
| [`TabPicker.tsx`](navigation/TabPicker.tsx.md)                         | The tab switcher opened with Space: searches, previews, switches, opens and closes the open tabs. |
| [`TopBar.tsx`](navigation/TopBar.tsx.md)                               | The toolbar floating over the workspace, which shrinks its controls when they would cover the chat. |
| [`TopBarSlots.tsx`](navigation/TopBarSlots.tsx.md)                     | Named places in the top bar into which a chat, editor or agent view renders its own controls. |
| [`UsageDashboard.tsx`](navigation/UsageDashboard.tsx.md)               | Dashboard of token use and cost over time, by provider, model, day and project. |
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
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/factory/`](factory.md)
- [`src/frontend/features/memory/`](memory.md)
- [`src/frontend/features/pi/`](pi.md)
- [`src/frontend/features/threads/`](threads.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
- [`src/frontend/lib/platform/`](../lib/platform.md)
- [`src/frontend/lib/settings/`](../lib/settings.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/features/conversation/`](conversation.md)
- [`src/frontend/features/editor/`](editor.md)
- [`src/frontend/features/editor/architecture/`](editor/architecture.md)
- [`src/frontend/features/editor/canvas/`](editor/canvas.md)
- [`src/frontend/features/editor/pdf/`](editor/pdf.md)
- [`src/frontend/features/factory/`](factory.md)
- [`src/frontend/features/notebook/`](notebook.md)
- [`src/frontend/features/workbench/`](workbench.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`InTopBar`](navigation/TopBarSlots.tsx.md#interface-InTopBar) | function | ×8 | ×26 | Renders `children` into the `name` slot, or nothing while that slot is not mounted. | `src/frontend/features/navigation/TopBarSlots.tsx:49-52` |
| [`TopBarSlotProvider`](navigation/TopBarSlots.tsx.md#interface-TopBarSlotProvider) | function | ×4 | ×10 | A scope of top-bar slots: consumers below see only the slots registered inside it, so a nested provider hides the outer… | `src/frontend/features/navigation/TopBarSlots.tsx:20-28` |
| [`TopBarPill`](navigation/TopBar.tsx.md#interface-TopBarPill) | function | ×3 | ×26 | Group controls on a raised surface: the composer's fill and depth, no outline. Hidden when empty. `ref` serves as a… | `src/frontend/features/navigation/TopBar.tsx:191-195` |
| [`TopBarSlot`](navigation/TopBarSlots.tsx.md#interface-TopBarSlot) | function | ×3 | ×34 | Registers the element `children` puts `ref` on as the `name` slot of the nearest provider. | `src/frontend/features/navigation/TopBarSlots.tsx:31-35` |
| [`useHasTopBarSlot`](navigation/TopBarSlots.tsx.md#interface-useHasTopBarSlot) | function | ×2 | ×2 | Whether every one of `names` has a mounted slot, for layouts that differ when their controls live in the top bar. | `src/frontend/features/navigation/TopBarSlots.tsx:43-46` |
| [`useTopBarSlot`](navigation/TopBarSlots.tsx.md#interface-useTopBarSlot) | function | ×2 | ×6 | The element registered as the `name` slot, null while none is mounted. | `src/frontend/features/navigation/TopBarSlots.tsx:38-40` |
| [`BranchProvider`](navigation/BranchContext.tsx.md#interface-BranchProvider) | function | ×1 | ×2 | Owns chat history list and branch metadata. | `src/frontend/features/navigation/BranchContext.tsx:42-106` |
| [`ITEM_KINDS`](navigation/itemKinds.ts.md#interface-ITEM_KINDS) | constant | ×1 | ×1 |  | `src/frontend/features/navigation/itemKinds.ts:33-97` |
| [`ProviderUsagePoll`](navigation/ProviderUsage.tsx.md#interface-ProviderUsagePoll) | function | ×1 | ×1 | Read the usage at once and every five minutes while the sidebar is open, for every tab at once. The app shell mounts it… | `src/frontend/features/navigation/ProviderUsage.tsx:83-87` |
| [`Sidebar`](navigation/Sidebar.tsx.md#interface-Sidebar) | function | ×1 | ×1 |  | `src/frontend/features/navigation/Sidebar.tsx:35-59` |
| [`SidebarProvider`](navigation/SidebarContext.tsx.md#interface-SidebarProvider) | function | ×1 | ×2 | Owns the sidebar collapsed flag, closed by default, and its width, shared by every tab and remembered on this device. | `src/frontend/features/navigation/SidebarContext.tsx:18-30` |
| [`TabManager`](navigation/TabManager.tsx.md#interface-TabManager) | function | ×1 | ×2 |  | `src/frontend/features/navigation/TabManager.tsx:139-365` |
| [`TabManagerHandle`](navigation/TabManager.tsx.md#interface-TabManagerHandle) | interface | ×1 | ×1 |  | `src/frontend/features/navigation/TabManager.tsx:30-42` |
| [`TabPicker`](navigation/TabPicker.tsx.md#interface-TabPicker) | function | ×1 | ×1 | Picker over every open tab, opened by Space: most recently active first, the highlight starting on the tab in front,… | `src/frontend/features/navigation/TabPicker.tsx:103-191` |
| [`TopBar`](navigation/TopBar.tsx.md#interface-TopBar) | function | ×1 | ×1 | Single-row app toolbar floating over the workspace, so content scrolls on underneath it. | `src/frontend/features/navigation/TopBar.tsx:161-186` |
| [`TopBarTransparent`](navigation/TopBar.tsx.md#interface-TopBarTransparent) | function | ×1 | ×11 | Place a control straight on the content without a backing. Hidden when empty. `ref` serves as a portal slot.… | `src/frontend/features/navigation/TopBar.tsx:198-200` |
| [`nextTab`](navigation/tabs.ts.md#interface-nextTab) | function | ×1 | ×1 | A fresh chat tab with `config` over the default tab config. | `src/frontend/features/navigation/tabs.ts:13-15` |
| [`tabShowingItem`](navigation/tabs.ts.md#interface-tabShowingItem) | function | ×1 | ×1 | The tab already showing file, plugin or Pi thread `item`, the active one first: opening it again switches there instead… | `src/frontend/features/navigation/tabs.ts:94-101` |
| [`useBranchActions`](navigation/BranchContext.tsx.md#interface-useBranchActions) | function | ×1 | ×1 |  | `src/frontend/features/navigation/BranchContext.tsx:112-114` |
| [`useSidebar`](navigation/SidebarContext.tsx.md#interface-useSidebar) | function | ×1 | ×1 |  | `src/frontend/features/navigation/SidebarContext.tsx:32-34` |

**`InTopBar`** · `src/frontend/features/navigation/TopBarSlots.tsx:49-52` · function · ×8 files · ×26 uses

```tsx
export function InTopBar({ name, children }: { name: TopBarSlotName; children: ReactNode })
```

Renders `children` into the `name` slot, or nothing while that slot is not mounted.

**`TopBarSlotProvider`** · `src/frontend/features/navigation/TopBarSlots.tsx:20-28` · function · ×4 files · ×10 uses

```tsx
export function TopBarSlotProvider({ children }: { children: ReactNode })
```

A scope of top-bar slots: consumers below see only the slots registered inside it, so a nested provider hides the outer ones.

**`TopBarPill`** · `src/frontend/features/navigation/TopBar.tsx:191-195` · function · ×3 files · ×26 uses

```tsx
export function TopBarPill({ children, ref }: { children?: ReactNode; ref?: Ref<HTMLDivElement>; raised?: boolean })
```

Group controls on a raised surface: the composer's fill and depth, no outline. Hidden when empty. `ref` serves as a portal slot.

**`TopBarSlot`** · `src/frontend/features/navigation/TopBarSlots.tsx:31-35` · function · ×3 files · ×34 uses

```tsx
export function TopBarSlot({ name, children }: { name: TopBarSlotName; children: (ref: RefCallback<HTMLElement>) => ReactNode })
```

Registers the element `children` puts `ref` on as the `name` slot of the nearest provider.

**`useHasTopBarSlot`** · `src/frontend/features/navigation/TopBarSlots.tsx:43-46` · function · ×2 files · ×2 uses

```tsx
export function useHasTopBarSlot(...names: TopBarSlotName[]): boolean
```

Whether every one of `names` has a mounted slot, for layouts that differ when their controls live in the top bar.

**`useTopBarSlot`** · `src/frontend/features/navigation/TopBarSlots.tsx:38-40` · function · ×2 files · ×6 uses

```tsx
export function useTopBarSlot(name: TopBarSlotName): HTMLElement | null
```

The element registered as the `name` slot, null while none is mounted.

**`BranchProvider`** · `src/frontend/features/navigation/BranchContext.tsx:42-106` · function · ×1 files · ×2 uses

```tsx
export function BranchProvider({ onFileClick, onHistoriesMoved, children }: {
  onFileClick: (file: string, qaIndex?: number) => void
  onHistoriesMoved?: (moves: ReadonlyMap<string, string>) => void
  children: ReactNode
})
```

Owns chat history list and branch metadata.

**`ITEM_KINDS`** · `src/frontend/features/navigation/itemKinds.ts:33-97` · constant · ×1 files · ×1 uses

```ts
export const ITEM_KINDS: Record<WorkspaceItem["kind"], ItemKind>
```

**`ProviderUsagePoll`** · `src/frontend/features/navigation/ProviderUsage.tsx:83-87` · function · ×1 files · ×1 uses

```tsx
export function ProviderUsagePoll()
```

Read the usage at once and every five minutes while the sidebar is open, for every tab at once. The app shell mounts it once.

**`Sidebar`** · `src/frontend/features/navigation/Sidebar.tsx:35-59` · function · ×1 files · ×1 uses

```tsx
export function Sidebar(props: SidebarBodyProps)
```

**`SidebarProvider`** · `src/frontend/features/navigation/SidebarContext.tsx:18-30` · function · ×1 files · ×2 uses

```tsx
export function SidebarProvider({ children }: { children: ReactNode })
```

Owns the sidebar collapsed flag, closed by default, and its width, shared by every tab and remembered on this device.

**`TabManager`** · `src/frontend/features/navigation/TabManager.tsx:139-365` · function · ×1 files · ×2 uses

```tsx
export function TabManager({ children, chrome, onTabsChange, onActiveTabChange, defaultConfig = DEFAULT_TAB_CONFIG, ref }: TabManagerProps)
```

**`TabManagerHandle`** · `src/frontend/features/navigation/TabManager.tsx:30-42` · interface · ×1 files · ×1 uses

```tsx
export interface TabManagerHandle
```

**`TabPicker`** · `src/frontend/features/navigation/TabPicker.tsx:103-191` · function · ×1 files · ×1 uses

```tsx
export function TabPicker()
```

Picker over every open tab, opened by Space: most recently active first, the highlight starting on the tab in front, the highlighted background tab shown live in the preview window. Closing the front tab leaves the start page in its place and keeps the picker open.

**`TopBar`** · `src/frontend/features/navigation/TopBar.tsx:161-186` · function · ×1 files · ×1 uses

```tsx
export function TopBar({ left, center, right, raised = false, adaptive = false, onFit }: {
  left?: ReactNode
  center?: ReactNode
  right?: ReactNode
  raised?: boolean
  adaptive?: boolean
  onFit?: (fit: TopBarFit) => void
})
```

Single-row app toolbar floating over the workspace, so content scrolls on underneath it.

Wrap every control in one of two containers:
- `TopBarPill` -> solid page-colored pill, for selectors and readouts (model, reasoning, tokens)
- `TopBarTransparent` -> no backing, for icon toggles (sidebar expanders, wide mode)

Examples
--------
>>> <TopBar
...   left={<>
...     <TopBarTransparent>{sidebarToggle}</TopBarTransparent>
...     <TopBarPill><ModelDropdown … /></TopBarPill>
...   </>}
...   right={<TopBarPill><ChatContextUsage … /></TopBarPill>}
... />

`center` sits in the middle of the bar between two equal side columns, so it stays centered and the left and right items
keep their places. Only when a side outgrows its half does the middle move over, nothing ever overlaps.

`adaptive` (a conversation's bar) fits the bar against the cards under it, see `TopBarFit`, and reports it to `onFit`:
1. Nothing covers the column: the bar floats as it is.
2. Names would: the model name and the context collapse and the pills get a brighter fill (`data-fit="compact"`).
3. Even collapsed they would: the bar keeps only its pills, in full and without a card behind them (`data-fit="card"`).
   The surface below starts under the bar and the column clips its cards there with an edge rounded like their corners, so nothing scrolls under the controls.

**`TopBarTransparent`** · `src/frontend/features/navigation/TopBar.tsx:198-200` · function · ×1 files · ×11 uses

```tsx
export function TopBarTransparent({ children, ref, fitIgnore = false }: { children?: ReactNode; ref?: Ref<HTMLDivElement>; fitIgnore?: boolean })
```

Place a control straight on the content without a backing. Hidden when empty. `ref` serves as a portal slot. `fitIgnore` marks one that is invisible until hovered, so `TopBar` does not count its room.

**`nextTab`** · `src/frontend/features/navigation/tabs.ts:13-15` · function · ×1 files · ×1 uses

```ts
export function nextTab(config?: Partial<TabConfig>): Tab
```

A fresh chat tab with `config` over the default tab config.

**`tabShowingItem`** · `src/frontend/features/navigation/tabs.ts:94-101` · function · ×1 files · ×1 uses

```ts
export function tabShowingItem(tabs: Tab[], item: WorkspaceItem, activeId: string): Tab | undefined
```

The tab already showing file, plugin or Pi thread `item`, the active one first: opening it again switches there instead of duplicating it. Reads the held item, shown or not.

**`useBranchActions`** · `src/frontend/features/navigation/BranchContext.tsx:112-114` · function · ×1 files · ×1 uses

```tsx
export function useBranchActions()
```

**`useSidebar`** · `src/frontend/features/navigation/SidebarContext.tsx:32-34` · function · ×1 files · ×1 uses

```tsx
export function useSidebar()
```
