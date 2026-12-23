# `src/frontend/features/navigation`

The app's navigation chrome: sidebar with project and code trees, tab strip and pickers, top bar and usage dashboard.

The Code section of the sidebar joins file mounts, git worktrees and the Pi sessions of each repository: `useCodeMounts` gathers them, `useWorktrees` lists a mount's git worktrees, and `workspaceTree` turns them into rows. Which repository a session belongs to is decided in `features/pi/usePiSidebar`, not here.

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                                   | Description |
| ---------------------------------------------------------------------- | --- |
| [`ArchiveSelector.tsx`](navigation/ArchiveSelector.tsx.md)             | ? |
| [`BranchContext.tsx`](navigation/BranchContext.tsx.md)                 | The chat history list and branch metadata, with stable actions in their own context. |
| [`ChatBranchPreview.tsx`](navigation/ChatBranchPreview.tsx.md)         | ? |
| [`FileMountPicker.tsx`](navigation/FileMountPicker.tsx.md)             | Picker that mounts a folder or clones a git link as a file root, with path completion. |
| [`ProviderUsage.tsx`](navigation/ProviderUsage.tsx.md)                 | The sidebar's provider usage meters and the five-minute poll that keeps them current. |
| [`Sidebar.tsx`](navigation/Sidebar.tsx.md)                             | The app sidebar: projects, notes, documents, file roots and their actions. |
| [`SidebarContext.tsx`](navigation/SidebarContext.tsx.md)               | ? |
| [`TabManager.tsx`](navigation/TabManager.tsx.md)                       | The tab manager: open tabs (restored from sessionStorage), the active tab and the tab switcher's previews. |
| [`TabPicker.tsx`](navigation/TabPicker.tsx.md)                         | The tab picker (Space): every open tab most recently active first (`useMarkTabActivity`), drawn like the agent session… |
| [`TopBar.tsx`](navigation/TopBar.tsx.md)                               | The floating single-row top bar and its control containers (`TopBarPill`, `TopBarTransparent`). |
| [`TopBarSlots.tsx`](navigation/TopBarSlots.tsx.md)                     | Named places in a tab's top bar that surfaces render their controls into by portal. |
| [`UsageDashboard.tsx`](navigation/UsageDashboard.tsx.md)               | ? |
| [`itemKinds.ts`](navigation/itemKinds.ts.md)                           | What the workspace knows about each kind of tab item, in one table: whether it holds a file, what counts as work in it,… |
| [`tabs.ts`](navigation/tabs.ts.md)                                     | Pure tab logic of the tab manager: new tabs, follow-ups to project moves and file renames, which open tab already shows… |
| [`useArchivedDirectories.ts`](navigation/useArchivedDirectories.ts.md) | ? |
| [`useCodeMounts.ts`](navigation/useCodeMounts.ts.md)                   | Data hook of the sidebar's Code section: mounts, worktrees, git status, archive state and each workspace's Pi sessions. |
| [`useDeleteChat.ts`](navigation/useDeleteChat.ts.md)                   | ? |
| [`useFileRename.ts`](navigation/useFileRename.ts.md)                   | ? |
| [`useGitStatus.ts`](navigation/useGitStatus.ts.md)                     | Git marks of changed files and their folders under the mounted roots, read when the sidebar opens and on focus. |
| [`useProjectActions.ts`](navigation/useProjectActions.ts.md)           | ? |
| [`useWorkspaceDocuments.ts`](navigation/useWorkspaceDocuments.ts.md)   | The sidebar's loose notes and project documents, with the actions that create, move, upload and delete them. |
| [`useWorkspaceSwitch.ts`](navigation/useWorkspaceSwitch.ts.md)         | ? |
| [`useWorktrees.tsx`](navigation/useWorktrees.tsx.md)                   | Lists, switches, creates and removes the git worktrees of each mounted clone for the sidebar's Worktrees folder. |
| [`workspaceTree.ts`](navigation/workspaceTree.ts.md)                   | Builds the sidebar's project/code tree rows: per project Chats, Canvases and Files, plus mounts. |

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
- [`src/frontend/features/editor/architecture/`](editor/architecture.md)
- [`src/frontend/features/editor/canvas/`](editor/canvas.md)
- [`src/frontend/features/editor/pdf/`](editor/pdf.md)
- [`src/frontend/features/factory/`](factory.md)
- [`src/frontend/features/notebook/`](notebook.md)
- [`src/frontend/features/workbench/`](workbench.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`InTopBar`](navigation/TopBarSlots.tsx.md#interface-InTopBar) | function | ×8 | ×24 | Renders `children` into the `name` slot, or nothing while that slot is not mounted. | `src/frontend/features/navigation/TopBarSlots.tsx:49-52` |
| [`TopBarPill`](navigation/TopBar.tsx.md#interface-TopBarPill) | function | ×3 | ×26 | Group controls on a raised surface: the composer's fill and depth, no outline. Hidden when empty. `ref` serves as a… | `src/frontend/features/navigation/TopBar.tsx:191-195` |
| [`TopBarSlotProvider`](navigation/TopBarSlots.tsx.md#interface-TopBarSlotProvider) | function | ×3 | ×8 | A scope of top-bar slots: consumers below see only the slots registered inside it, so a nested provider hides the outer… | `src/frontend/features/navigation/TopBarSlots.tsx:20-28` |
| [`useHasTopBarSlot`](navigation/TopBarSlots.tsx.md#interface-useHasTopBarSlot) | function | ×3 | ×3 | Whether every one of `names` has a mounted slot, for layouts that differ when their controls live in the top bar. | `src/frontend/features/navigation/TopBarSlots.tsx:43-46` |
| [`TopBarSlot`](navigation/TopBarSlots.tsx.md#interface-TopBarSlot) | function | ×2 | ×28 | Registers the element `children` puts `ref` on as the `name` slot of the nearest provider. | `src/frontend/features/navigation/TopBarSlots.tsx:31-35` |
| [`useTopBarSlot`](navigation/TopBarSlots.tsx.md#interface-useTopBarSlot) | function | ×2 | ×6 | The element registered as the `name` slot, null while none is mounted. | `src/frontend/features/navigation/TopBarSlots.tsx:38-40` |
| [`BranchProvider`](navigation/BranchContext.tsx.md#interface-BranchProvider) | function | ×1 | ×2 | Owns chat history list and branch metadata. | `src/frontend/features/navigation/BranchContext.tsx:42-106` |
| [`ITEM_KINDS`](navigation/itemKinds.ts.md#interface-ITEM_KINDS) | constant | ×1 | ×1 |  | `src/frontend/features/navigation/itemKinds.ts:33-91` |
| [`ProviderUsagePoll`](navigation/ProviderUsage.tsx.md#interface-ProviderUsagePoll) | function | ×1 | ×1 | Read the usage at once and every five minutes while the sidebar is open, for every tab at once. The app shell mounts it… | `src/frontend/features/navigation/ProviderUsage.tsx:77-81` |
| [`Sidebar`](navigation/Sidebar.tsx.md#interface-Sidebar) | function | ×1 | ×1 |  | `src/frontend/features/navigation/Sidebar.tsx:57-187` |
| [`SidebarProvider`](navigation/SidebarContext.tsx.md#interface-SidebarProvider) | function | ×1 | ×2 | Owns the sidebar collapsed flag, closed by default, and its width, shared by every tab and remembered on this device. | `src/frontend/features/navigation/SidebarContext.tsx:18-30` |
| [`TabManager`](navigation/TabManager.tsx.md#interface-TabManager) | function | ×1 | ×2 |  | `src/frontend/features/navigation/TabManager.tsx:123-346` |
| [`TabManagerHandle`](navigation/TabManager.tsx.md#interface-TabManagerHandle) | interface | ×1 | ×1 |  | `src/frontend/features/navigation/TabManager.tsx:27-38` |
| [`TabPicker`](navigation/TabPicker.tsx.md#interface-TabPicker) | function | ×1 | ×1 | Picker over every open tab, opened by Space: most recently active first, the highlight starting on the tab in front,… | `src/frontend/features/navigation/TabPicker.tsx:102-196` |
| [`TopBar`](navigation/TopBar.tsx.md#interface-TopBar) | function | ×1 | ×1 | Single-row app toolbar floating over the workspace, so content scrolls on underneath it. | `src/frontend/features/navigation/TopBar.tsx:161-186` |
| [`TopBarTransparent`](navigation/TopBar.tsx.md#interface-TopBarTransparent) | function | ×1 | ×11 | Place a control straight on the content without a backing. Hidden when empty. `ref` serves as a portal slot.… | `src/frontend/features/navigation/TopBar.tsx:198-200` |
| [`nextTab`](navigation/tabs.ts.md#interface-nextTab) | function | ×1 | ×1 | A fresh chat tab with `config` over the default tab config. | `src/frontend/features/navigation/tabs.ts:13-15` |
| [`tabLabel`](navigation/tabs.ts.md#interface-tabLabel) | function | ×1 | ×1 | Activity description of `tab` for screen readers; a chat and the scratch canvas show their latest mode label. | `src/frontend/features/navigation/tabs.ts:164-167` |
| [`useBranchActions`](navigation/BranchContext.tsx.md#interface-useBranchActions) | function | ×1 | ×1 |  | `src/frontend/features/navigation/BranchContext.tsx:112-114` |
| [`useSidebar`](navigation/SidebarContext.tsx.md#interface-useSidebar) | function | ×1 | ×1 |  | `src/frontend/features/navigation/SidebarContext.tsx:32-34` |

**`InTopBar`** · `src/frontend/features/navigation/TopBarSlots.tsx:49-52` · function · ×8 files · ×24 uses

```tsx
export function InTopBar({ name, children }: { name: TopBarSlotName; children: ReactNode })
```

Renders `children` into the `name` slot, or nothing while that slot is not mounted.

**`TopBarPill`** · `src/frontend/features/navigation/TopBar.tsx:191-195` · function · ×3 files · ×26 uses

```tsx
export function TopBarPill({ children, ref }: { children?: ReactNode; ref?: Ref<HTMLDivElement>; raised?: boolean })
```

Group controls on a raised surface: the composer's fill and depth, no outline. Hidden when empty. `ref` serves as a portal slot.

**`TopBarSlotProvider`** · `src/frontend/features/navigation/TopBarSlots.tsx:20-28` · function · ×3 files · ×8 uses

```tsx
export function TopBarSlotProvider({ children }: { children: ReactNode })
```

A scope of top-bar slots: consumers below see only the slots registered inside it, so a nested provider hides the outer ones.

**`useHasTopBarSlot`** · `src/frontend/features/navigation/TopBarSlots.tsx:43-46` · function · ×3 files · ×3 uses

```tsx
export function useHasTopBarSlot(...names: TopBarSlotName[]): boolean
```

Whether every one of `names` has a mounted slot, for layouts that differ when their controls live in the top bar.

**`TopBarSlot`** · `src/frontend/features/navigation/TopBarSlots.tsx:31-35` · function · ×2 files · ×28 uses

```tsx
export function TopBarSlot({ name, children }: { name: TopBarSlotName; children: (ref: RefCallback<HTMLElement>) => ReactNode })
```

Registers the element `children` puts `ref` on as the `name` slot of the nearest provider.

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

**`ITEM_KINDS`** · `src/frontend/features/navigation/itemKinds.ts:33-91` · constant · ×1 files · ×1 uses

```ts
export const ITEM_KINDS: Record<WorkspaceItem["kind"], ItemKind>
```

**`ProviderUsagePoll`** · `src/frontend/features/navigation/ProviderUsage.tsx:77-81` · function · ×1 files · ×1 uses

```tsx
export function ProviderUsagePoll()
```

Read the usage at once and every five minutes while the sidebar is open, for every tab at once. The app shell mounts it once.

**`Sidebar`** · `src/frontend/features/navigation/Sidebar.tsx:57-187` · function · ×1 files · ×1 uses

```tsx
export function Sidebar(props: SidebarProps)
```

**`SidebarProvider`** · `src/frontend/features/navigation/SidebarContext.tsx:18-30` · function · ×1 files · ×2 uses

```tsx
export function SidebarProvider({ children }: { children: ReactNode })
```

Owns the sidebar collapsed flag, closed by default, and its width, shared by every tab and remembered on this device.

**`TabManager`** · `src/frontend/features/navigation/TabManager.tsx:123-346` · function · ×1 files · ×2 uses

```tsx
export function TabManager({ children, chrome, onTabsChange, onActiveTabChange, defaultConfig = DEFAULT_TAB_CONFIG, ref }: TabManagerProps)
```

**`TabManagerHandle`** · `src/frontend/features/navigation/TabManager.tsx:27-38` · interface · ×1 files · ×1 uses

```tsx
export interface TabManagerHandle
```

**`TabPicker`** · `src/frontend/features/navigation/TabPicker.tsx:102-196` · function · ×1 files · ×1 uses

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

**`tabLabel`** · `src/frontend/features/navigation/tabs.ts:164-167` · function · ×1 files · ×1 uses

```ts
export function tabLabel(tab: Tab, modeLabel: string | undefined, shownName: ShownName): string
```

Activity description of `tab` for screen readers; a chat and the scratch canvas show their latest mode label.

**`useBranchActions`** · `src/frontend/features/navigation/BranchContext.tsx:112-114` · function · ×1 files · ×1 uses

```tsx
export function useBranchActions()
```

**`useSidebar`** · `src/frontend/features/navigation/SidebarContext.tsx:32-34` · function · ×1 files · ×1 uses

```tsx
export function useSidebar()
```
