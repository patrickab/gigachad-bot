# `src/frontend/features/navigation/tabs.ts`

The rules for tabs, free of UI: where an item opens, what moves and deletions do to tabs, and how tabs are restored.

The tab manager applies these functions to its state. The file also defines the shared tab strip context through which the tab picker reads and drives the tabs.

Consumes:
- The per-kind table for which items hold a file, when two items are the same and how they are named
- The storage key shapes `project/<slug>/…` and `note/…`, which name the project of a moved file

Provides:
- Lookup of the tab already showing a file, plugin, view or agent thread, preferring the front tab
- The id under which the editors of a tab's item are saved: its path, but an id of the tab's own for an agent item, whose path is only a repository that other tabs show too
- Tabs after a project rename, a file's rename or move, or a deletion, returning the same tab object when nothing applies
- Saved tabs parsed with current defaults, null when malformed or empty
- Category and name for the visible surface of a tab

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
- An image opened from a LaTeX workbench goes to a new tab, so the workbench keeps its Neovim session and chat
- Older saved tabs are still read: `appMode` is translated to the current shape, and tabs of unknown kinds are dropped
- A saved tab without `chatProjectSlug` takes its history file's project, else the tab's; for an unsaved chat under a shown or closed file that is possibly the file's project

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
- [`src/frontend/app/_components/WorkspaceSurface.tsx`](../../app/_components/WorkspaceSurface.tsx.md)
- [`src/frontend/features/navigation/TabManager.tsx`](TabManager.tsx.md)
- [`src/frontend/features/navigation/TabPicker.tsx`](TabPicker.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TabStripContext`](#interface-TabStripContext) | constant | ×3 | ×4 |  | `src/frontend/features/navigation/tabs.ts:204` |
| [`TabStripValue`](#interface-TabStripValue) | interface | ×2 | ×2 | What the tab picker shows of the open tabs and does with them. | `src/frontend/features/navigation/tabs.ts:190-203` |
| [`nextTab`](#interface-nextTab) | function | ×2 | ×7 | A fresh chat tab with `config` over the default tab config. | `src/frontend/features/navigation/tabs.ts:21-23` |
| [`savedItemId`](#interface-savedItemId) | function | ×2 | ×2 | The id under which `saveOpenDocument` saves the editors of `item` in tab `tabId`: its document's path. A session's path… | `src/frontend/features/navigation/tabs.ts:16-18` |
| [`tabShowingItem`](#interface-tabShowingItem) | function | ×2 | ×3 | The tab that holds the same file, plugin, view or Pi thread as `item`, the active one first. Undefined for items that… | `src/frontend/features/navigation/tabs.ts:92-98` |
| [`OpenTabs`](#interface-OpenTabs) | interface | ×1 | ×2 | The open tabs, one of them in front. | `src/frontend/features/navigation/tabs.ts:11` |
| [`TabPeek`](#interface-TabPeek) | interface | ×1 | ×1 | The previewed tab and the box it is scaled into. | `src/frontend/features/navigation/tabs.ts:184-187` |
| [`filesOfTabs`](#interface-filesOfTabs) | function | ×1 | ×1 | The paths of the files `tabs` hold. | `src/frontend/features/navigation/tabs.ts:132-138` |
| [`frontTab`](#interface-frontTab) | constant | ×1 | ×7 |  | `src/frontend/features/navigation/tabs.ts:13` |
| [`opensBesideWorkbench`](#interface-opensBesideWorkbench) | function | ×1 | ×1 | Whether `item` opens in a new tab instead of `active`: an image opens beside a LaTeX workbench, which goes on with its… | `src/frontend/features/navigation/tabs.ts:86-89` |
| [`parseSavedTabs`](#interface-parseSavedTabs) | function | ×1 | ×1 | The tabs of `raw`, an `OpenTabs` as JSON that an older build may have saved. Null when it holds none or is malformed. | `src/frontend/features/navigation/tabs.ts:110-129` |
| [`projectOfMovedFile`](#interface-projectOfMovedFile) | function | ×1 | ×1 | The project that stores the file `path`, null for a loose note, `currentSlug` for a file on disk. | `src/frontend/features/navigation/tabs.ts:51-54` |
| [`relocatedTab`](#interface-relocatedTab) | function | ×1 | ×1 | `tab` after project `oldSlug` became `newSlug`, files in the project's workbench folder included; `tab` itself when… | `src/frontend/features/navigation/tabs.ts:26-48` |
| [`renamedTab`](#interface-renamedTab) | function | ×1 | ×1 | `tab` after the file `oldPath` moved to `newPath`, `tab` itself when it does not hold it. | `src/frontend/features/navigation/tabs.ts:62-68` |
| [`tabAfterClosing`](#interface-tabAfterClosing) | function | ×1 | ×1 | The tab that takes over when `id` closes: the one it was opened from, else the one before it, else the new first tab.… | `src/frontend/features/navigation/tabs.ts:169-174` |
| [`tabLocation`](#interface-tabLocation) | function | ×1 | ×1 | Category and name of what `tab` shows. | `src/frontend/features/navigation/tabs.ts:177-181` |
| [`tabsAfterRemoval`](#interface-tabsAfterRemoval) | function | ×1 | ×1 | The open tabs after the file or folder `path` was deleted, the same `tabs` when none held it. | `src/frontend/features/navigation/tabs.ts:153-166` |
| [`texBufferShown`](#interface-texBufferShown) | function | ×1 | ×1 | `tab` showing the file at `path` in its workbench, whose editor session, chat and project folder carry on. | `src/frontend/features/navigation/tabs.ts:79-83` |
| [`texProjectTab`](#interface-texProjectTab) | function | ×1 | ×1 | The workbench tab whose LaTeX project holds the file `item`, the active one first. It shows the file as another buffer. | `src/frontend/features/navigation/tabs.ts:71-76` |
| [`showsRemoved`](#interface-showsRemoved) | function | ×0 | ×0 | Whether the file of `tab`, or its LaTeX project folder, is or lies inside the deleted `path`. | `src/frontend/features/navigation/tabs.ts:141-145` |

<a id="interface-TabStripContext"></a>

**`TabStripContext`** · `src/frontend/features/navigation/tabs.ts:204` · constant · ×3 files · ×4 uses

```ts
export const TabStripContext
```

<a id="interface-TabStripValue"></a>

**`TabStripValue`** · `src/frontend/features/navigation/tabs.ts:190-203` · interface · ×2 files · ×2 uses

```ts
export interface TabStripValue
```

What the tab picker shows of the open tabs and does with them.

<a id="interface-nextTab"></a>

**`nextTab`** · `src/frontend/features/navigation/tabs.ts:21-23` · function · ×2 files · ×7 uses

```ts
export function nextTab(config?: Partial<TabConfig>): Tab
```

A fresh chat tab with `config` over the default tab config.

<a id="interface-savedItemId"></a>

**`savedItemId`** · `src/frontend/features/navigation/tabs.ts:16-18` · function · ×2 files · ×2 uses

```ts
export function savedItemId(tabId: string, item: WorkspaceItem): string
```

The id under which `saveOpenDocument` saves the editors of `item` in tab `tabId`: its document's path. A session's path is only its repository, which other tabs show too, so it has an id of its tab's own.

<a id="interface-tabShowingItem"></a>

**`tabShowingItem`** · `src/frontend/features/navigation/tabs.ts:92-98` · function · ×2 files · ×3 uses

```ts
export function tabShowingItem(tabs: Tab[], item: WorkspaceItem, activeId: string): Tab | undefined
```

The tab that holds the same file, plugin, view or Pi thread as `item`, the active one first. Undefined for items that may open twice.

<a id="interface-OpenTabs"></a>

**`OpenTabs`** · `src/frontend/features/navigation/tabs.ts:11` · interface · ×1 files · ×2 uses

```ts
export interface OpenTabs
```

The open tabs, one of them in front.

<a id="interface-TabPeek"></a>

**`TabPeek`** · `src/frontend/features/navigation/tabs.ts:184-187` · interface · ×1 files · ×1 uses

```ts
export interface TabPeek
```

The previewed tab and the box it is scaled into.

<a id="interface-filesOfTabs"></a>

**`filesOfTabs`** · `src/frontend/features/navigation/tabs.ts:132-138` · function · ×1 files · ×1 uses

```ts
export function filesOfTabs(tabs: readonly Tab[]): Set<string>
```

The paths of the files `tabs` hold.

<a id="interface-frontTab"></a>

**`frontTab`** · `src/frontend/features/navigation/tabs.ts:13` · constant · ×1 files · ×7 uses

```ts
export const frontTab
```

<a id="interface-opensBesideWorkbench"></a>

**`opensBesideWorkbench`** · `src/frontend/features/navigation/tabs.ts:86-89` · function · ×1 files · ×1 uses

```ts
export function opensBesideWorkbench(active: Tab | undefined, item: WorkspaceItem): boolean
```

Whether `item` opens in a new tab instead of `active`: an image opens beside a LaTeX workbench, which goes on with its Neovim session and chat.

<a id="interface-parseSavedTabs"></a>

**`parseSavedTabs`** · `src/frontend/features/navigation/tabs.ts:110-129` · function · ×1 files · ×1 uses

```ts
export function parseSavedTabs(raw: string | null): OpenTabs | null
```

The tabs of `raw`, an `OpenTabs` as JSON that an older build may have saved. Null when it holds none or is malformed.

<a id="interface-projectOfMovedFile"></a>

**`projectOfMovedFile`** · `src/frontend/features/navigation/tabs.ts:51-54` · function · ×1 files · ×1 uses

```ts
export function projectOfMovedFile(path: string, currentSlug: string | null): string | null
```

The project that stores the file `path`, null for a loose note, `currentSlug` for a file on disk.

<a id="interface-relocatedTab"></a>

**`relocatedTab`** · `src/frontend/features/navigation/tabs.ts:26-48` · function · ×1 files · ×1 uses

```ts
export function relocatedTab(tab: Tab, oldSlug: string, newSlug: string): Tab
```

`tab` after project `oldSlug` became `newSlug`, files in the project's workbench folder included; `tab` itself when nothing of it is in the project.

<a id="interface-renamedTab"></a>

**`renamedTab`** · `src/frontend/features/navigation/tabs.ts:62-68` · function · ×1 files · ×1 uses

```ts
export function renamedTab(tab: Tab, oldPath: string, newPath: string): Tab
```

`tab` after the file `oldPath` moved to `newPath`, `tab` itself when it does not hold it.

- The item takes the project of `newPath`, the tab too unless its chat covers the item
- A workbench item and a notebook keep their editor session

<a id="interface-tabAfterClosing"></a>

**`tabAfterClosing`** · `src/frontend/features/navigation/tabs.ts:169-174` · function · ×1 files · ×1 uses

```ts
export function tabAfterClosing(tabs: Tab[], id: string): Tab | undefined
```

The tab that takes over when `id` closes: the one it was opened from, else the one before it, else the new first tab. Undefined when none is left.

<a id="interface-tabLocation"></a>

**`tabLocation`** · `src/frontend/features/navigation/tabs.ts:177-181` · function · ×1 files · ×1 uses

```ts
export function tabLocation(tab: Tab, shownName: ShownName)
```

Category and name of what `tab` shows.

<a id="interface-tabsAfterRemoval"></a>

**`tabsAfterRemoval`** · `src/frontend/features/navigation/tabs.ts:153-166` · function · ×1 files · ×1 uses

```ts
export function tabsAfterRemoval(tabs: Tab[], path: string, activeId: string, fresh: () => Tab): OpenTabs
```

The open tabs after the file or folder `path` was deleted, the same `tabs` when none held it.

- A tab that shows it closes, one that holds it behind its chat stays without it
- The next remaining tab before a closed front tab takes over, else the first, or a `fresh` one when none is left

<a id="interface-texBufferShown"></a>

**`texBufferShown`** · `src/frontend/features/navigation/tabs.ts:79-83` · function · ×1 files · ×1 uses

```ts
export function texBufferShown(tab: Tab, path: string): Tab
```

`tab` showing the file at `path` in its workbench, whose editor session, chat and project folder carry on.

<a id="interface-texProjectTab"></a>

**`texProjectTab`** · `src/frontend/features/navigation/tabs.ts:71-76` · function · ×1 files · ×1 uses

```ts
export function texProjectTab(tabs: Tab[], item: WorkspaceItem, activeId: string): Tab | undefined
```

The workbench tab whose LaTeX project holds the file `item`, the active one first. It shows the file as another buffer.

<a id="interface-showsRemoved"></a>

**`showsRemoved`** · `src/frontend/features/navigation/tabs.ts:141-145` · function · ×0 files · ×0 uses

```ts
export function showsRemoved(tab: Tab, path: string): boolean
```

Whether the file of `tab`, or its LaTeX project folder, is or lies inside the deleted `path`.
