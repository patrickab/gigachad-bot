# `src/frontend/features/navigation/tabs.ts`

The rules for tabs, free of UI: where an item opens, what moves and deletions do to tabs, and how tabs are restored.

The tab manager applies these functions to its state. The file also defines the shared tab strip context through which the tab picker reads and drives the tabs.

Consumes:
- The per-kind table for which items hold a file and how they are named
- The storage key shapes `project/<slug>/…` and `note/…`, which name the project of a moved file

Provides:
- Lookup of the tab already showing a file, plugin or agent thread, preferring the front tab
- Tabs after a project rename, a file's rename or move, or a deletion, returning the same tab object when nothing applies
- Saved tabs parsed with current defaults, null when malformed or empty
- Names and screen reader labels for the visible surface of a tab

Invariants:
- Matching, moving and removal read the item a tab holds even when it is hidden behind its chat; names read only what is visible
- A moved file's item takes the project of its new path, none for a loose note: editors save by project and file name and would otherwise write into the old project
- A renamed workbench file keeps its editor session key; a moved project drops it, since the file is remounted
- A project rename reaches the chat's project too, also while an item of another project is shown

Facts:
- A file moved onto disk keeps the item's project, since a disk path names none
- A tab whose chat covers the moved item keeps its own project, which is the chat's
- A removal with an empty or root path is ignored, since it would close every tab
- A tab holding a deleted file hidden behind its chat stays open and only lets go of the file
- An image opened from a LaTeX workbench goes to a new tab, so the Neovim session and unsaved buffers survive
- Older saved tabs are still read: `appMode` is translated to the current shape, and tabs of unknown kinds are dropped
- A saved tab without `chatProjectSlug` takes its history file's project, else the tab's; for an unsaved chat under a shown or closed file that is possibly the file's project
- Agent tabs saved without a thread id are matched by their legacy session id
- Plugins are matched by name and project, files by item kind and path

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/navigation/itemKinds.ts`](itemKinds.ts.md)
- [`src/frontend/lib/domain/workbench.ts`](../../lib/domain/workbench.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/app/_components/FloatViewButton.tsx`](../../app/_components/FloatViewButton.tsx.md)
- [`src/frontend/features/navigation/TabManager.tsx`](TabManager.tsx.md)
- [`src/frontend/features/navigation/TabPicker.tsx`](TabPicker.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TabStripContext`](#interface-TabStripContext) | constant | ×3 | ×4 |  | `src/frontend/features/navigation/tabs.ts:220` |
| [`TabStripValue`](#interface-TabStripValue) | interface | ×2 | ×2 | Tab state and actions shared by the top bar's tab picker. | `src/frontend/features/navigation/tabs.ts:203-219` |
| [`nextTab`](#interface-nextTab) | function | ×2 | ×7 | A fresh chat tab with `config` over the default tab config. | `src/frontend/features/navigation/tabs.ts:13-15` |
| [`tabShowingItem`](#interface-tabShowingItem) | function | ×2 | ×3 | The tab already showing file, plugin or Pi thread `item`, the active one first: opening it again switches there instead… | `src/frontend/features/navigation/tabs.ts:96-104` |
| [`TabPeek`](#interface-TabPeek) | interface | ×1 | ×1 | The tab the tab picker previews and the box in its card the tab is scaled into. | `src/frontend/features/navigation/tabs.ts:197-200` |
| [`filesOfTabs`](#interface-filesOfTabs) | function | ×1 | ×1 | The paths of the files `tabs` hold: a tab holds its file item's file whether or not its editor is open, until the tab… | `src/frontend/features/navigation/tabs.ts:141-147` |
| [`opensBesideWorkbench`](#interface-opensBesideWorkbench) | function | ×1 | ×1 | Whether `item` opens in a new tab, not in `active`: an image from a LaTeX workbench tab, so its Neovim session and… | `src/frontend/features/navigation/tabs.ts:78-81` |
| [`parseSavedTabs`](#interface-parseSavedTabs) | function | ×1 | ×1 | The tabs `raw` (a `JSON.stringify(SavedTabs)`) holds with current config defaults, or null when it holds none or is… | `src/frontend/features/navigation/tabs.ts:119-138` |
| [`projectOfMovedFile`](#interface-projectOfMovedFile) | function | ×1 | ×1 | The project that stores the file `path`, null for a loose note. A file on disk names none and stays in `currentSlug`. | `src/frontend/features/navigation/tabs.ts:43-46` |
| [`relocatedTab`](#interface-relocatedTab) | function | ×1 | ×1 | `tab` with its project references moved from `oldSlug` to `newSlug`, or `tab` itself when it has none. A file in the… | `src/frontend/features/navigation/tabs.ts:18-40` |
| [`renamedTab`](#interface-renamedTab) | function | ×1 | ×1 | `tab` with its file item moved from `oldPath` to `newPath` by a rename or a move, or `tab` itself. Reads the held item,… | `src/frontend/features/navigation/tabs.ts:54-60` |
| [`tabAfterClosing`](#interface-tabAfterClosing) | function | ×1 | ×1 | Id of the tab that takes over when `id` closes: the one before it, else the new first tab. | `src/frontend/features/navigation/tabs.ts:176-181` |
| [`tabLabel`](#interface-tabLabel) | function | ×1 | ×1 | Activity description of `tab` for screen readers; a chat shows its latest mode label. | `src/frontend/features/navigation/tabs.ts:191-194` |
| [`tabLocation`](#interface-tabLocation) | function | ×1 | ×1 | Describe the visible surface, not a background item retained by the tab; `shownName` resolves project display names. | `src/frontend/features/navigation/tabs.ts:184-188` |
| [`tabsAfterRemoval`](#interface-tabsAfterRemoval) | function | ×1 | ×1 | `tabs` without the ones showing the deleted `path`, and the tab to show: `activeId` while it stays, else the nearest… | `src/frontend/features/navigation/tabs.ts:160-173` |
| [`texBufferShown`](#interface-texBufferShown) | function | ×1 | ×2 | `tab` showing the file at `path` as another buffer of its workbench item: the editor session, chat and project folder… | `src/frontend/features/navigation/tabs.ts:71-75` |
| [`texProjectTab`](#interface-texProjectTab) | function | ×1 | ×1 | The tab to show LaTeX file `item` in as another buffer: a workbench tab whose project folder holds it, the active one… | `src/frontend/features/navigation/tabs.ts:63-68` |
| [`SavedTabs`](#interface-SavedTabs) | interface | ×0 | ×0 | Open tabs saved across a reload of this browser tab. | `src/frontend/features/navigation/tabs.ts:107` |
| [`showsRemoved`](#interface-showsRemoved) | function | ×0 | ×0 | Whether `tab` shows the deleted `path` (a file or a folder): its file item lies inside it, or it is a workbench of a… | `src/frontend/features/navigation/tabs.ts:150-154` |

<a id="interface-TabStripContext"></a>

**`TabStripContext`** · `src/frontend/features/navigation/tabs.ts:220` · constant · ×3 files · ×4 uses

```ts
export const TabStripContext
```

<a id="interface-TabStripValue"></a>

**`TabStripValue`** · `src/frontend/features/navigation/tabs.ts:203-219` · interface · ×2 files · ×2 uses

```ts
export interface TabStripValue
```

Tab state and actions shared by the top bar's tab picker.

<a id="interface-nextTab"></a>

**`nextTab`** · `src/frontend/features/navigation/tabs.ts:13-15` · function · ×2 files · ×7 uses

```ts
export function nextTab(config?: Partial<TabConfig>): Tab
```

A fresh chat tab with `config` over the default tab config.

<a id="interface-tabShowingItem"></a>

**`tabShowingItem`** · `src/frontend/features/navigation/tabs.ts:96-104` · function · ×2 files · ×3 uses

```ts
export function tabShowingItem(tabs: Tab[], item: WorkspaceItem, activeId: string): Tab | undefined
```

The tab already showing file, plugin or Pi thread `item`, the active one first: opening it again switches there instead of duplicating it. Reads the held item, shown or not.

<a id="interface-TabPeek"></a>

**`TabPeek`** · `src/frontend/features/navigation/tabs.ts:197-200` · interface · ×1 files · ×1 uses

```ts
export interface TabPeek
```

The tab the tab picker previews and the box in its card the tab is scaled into.

<a id="interface-filesOfTabs"></a>

**`filesOfTabs`** · `src/frontend/features/navigation/tabs.ts:141-147` · function · ×1 files · ×1 uses

```ts
export function filesOfTabs(tabs: readonly Tab[]): Set<string>
```

The paths of the files `tabs` hold: a tab holds its file item's file whether or not its editor is open, until the tab closes or takes another item. Reads the held item, shown or not.

<a id="interface-opensBesideWorkbench"></a>

**`opensBesideWorkbench`** · `src/frontend/features/navigation/tabs.ts:78-81` · function · ×1 files · ×1 uses

```ts
export function opensBesideWorkbench(active: Tab | undefined, item: WorkspaceItem): boolean
```

Whether `item` opens in a new tab, not in `active`: an image from a LaTeX workbench tab, so its Neovim session and unsaved buffers survive.

<a id="interface-parseSavedTabs"></a>

**`parseSavedTabs`** · `src/frontend/features/navigation/tabs.ts:119-138` · function · ×1 files · ×1 uses

```ts
export function parseSavedTabs(raw: string | null): SavedTabs | null
```

The tabs `raw` (a `JSON.stringify(SavedTabs)`) holds with current config defaults, or null when it holds none or is malformed.

<a id="interface-projectOfMovedFile"></a>

**`projectOfMovedFile`** · `src/frontend/features/navigation/tabs.ts:43-46` · function · ×1 files · ×1 uses

```ts
export function projectOfMovedFile(path: string, currentSlug: string | null): string | null
```

The project that stores the file `path`, null for a loose note. A file on disk names none and stays in `currentSlug`.

<a id="interface-relocatedTab"></a>

**`relocatedTab`** · `src/frontend/features/navigation/tabs.ts:18-40` · function · ×1 files · ×1 uses

```ts
export function relocatedTab(tab: Tab, oldSlug: string, newSlug: string): Tab
```

`tab` with its project references moved from `oldSlug` to `newSlug`, or `tab` itself when it has none. A file in the project's workbench folder moves with it. Reads the held item, shown or not.

<a id="interface-renamedTab"></a>

**`renamedTab`** · `src/frontend/features/navigation/tabs.ts:54-60` · function · ×1 files · ×1 uses

```ts
export function renamedTab(tab: Tab, oldPath: string, newPath: string): Tab
```

`tab` with its file item moved from `oldPath` to `newPath` by a rename or a move, or `tab` itself. Reads the held item, shown or not.

- The item takes the project of `newPath`: editors save by project and file name. The tab takes it too unless its chat covers the item
- A workbench item keeps its editor session; a view names itself again once it shows

<a id="interface-tabAfterClosing"></a>

**`tabAfterClosing`** · `src/frontend/features/navigation/tabs.ts:176-181` · function · ×1 files · ×1 uses

```ts
export function tabAfterClosing(tabs: Tab[], id: string): string
```

Id of the tab that takes over when `id` closes: the one before it, else the new first tab.

<a id="interface-tabLabel"></a>

**`tabLabel`** · `src/frontend/features/navigation/tabs.ts:191-194` · function · ×1 files · ×1 uses

```ts
export function tabLabel(tab: Tab, modeLabel: string | undefined, shownName: ShownName): string
```

Activity description of `tab` for screen readers; a chat shows its latest mode label.

<a id="interface-tabLocation"></a>

**`tabLocation`** · `src/frontend/features/navigation/tabs.ts:184-188` · function · ×1 files · ×1 uses

```ts
export function tabLocation(tab: Tab, shownName: ShownName)
```

Describe the visible surface, not a background item retained by the tab; `shownName` resolves project display names.

<a id="interface-tabsAfterRemoval"></a>

**`tabsAfterRemoval`** · `src/frontend/features/navigation/tabs.ts:160-173` · function · ×1 files · ×1 uses

```ts
export function tabsAfterRemoval(tabs: Tab[], path: string, activeId: string, fresh: () => Tab): { tabs: Tab[]; activeId: string }
```

`tabs` without the ones showing the deleted `path`, and the tab to show: `activeId` while it stays, else the nearest remaining tab before it, else the first.
A tab holding it hidden behind its chat stays and lets go of it. Every tab gone leaves `fresh` alone.

<a id="interface-texBufferShown"></a>

**`texBufferShown`** · `src/frontend/features/navigation/tabs.ts:71-75` · function · ×1 files · ×2 uses

```ts
export function texBufferShown(tab: Tab, path: string): Tab
```

`tab` showing the file at `path` as another buffer of its workbench item: the editor session, chat and project folder carry on.

<a id="interface-texProjectTab"></a>

**`texProjectTab`** · `src/frontend/features/navigation/tabs.ts:63-68` · function · ×1 files · ×1 uses

```ts
export function texProjectTab(tabs: Tab[], item: WorkspaceItem, activeId: string): Tab | undefined
```

The tab to show LaTeX file `item` in as another buffer: a workbench tab whose project folder holds it, the active one first. Reads the held item, shown or not.

<a id="interface-SavedTabs"></a>

**`SavedTabs`** · `src/frontend/features/navigation/tabs.ts:107` · interface · ×0 files · ×0 uses

```ts
export interface SavedTabs
```

Open tabs saved across a reload of this browser tab.

<a id="interface-showsRemoved"></a>

**`showsRemoved`** · `src/frontend/features/navigation/tabs.ts:150-154` · function · ×0 files · ×0 uses

```ts
export function showsRemoved(tab: Tab, path: string): boolean
```

Whether `tab` shows the deleted `path` (a file or a folder): its file item lies inside it, or it is a workbench of a LaTeX project folder inside it.
