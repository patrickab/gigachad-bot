# `src/frontend/features/navigation/tabs.ts`

Pure tab logic of the tab manager: new tabs, follow-ups to project moves and file renames, which open tab already shows…

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/factory/items.ts`](../factory/items.ts.md)
- [`src/frontend/lib/domain/workbench.ts`](../../lib/domain/workbench.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)
- [`src/frontend/features/navigation/TabManager.tsx`](TabManager.tsx.md)
- [`src/frontend/features/navigation/TabPicker.tsx`](TabPicker.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TabStripContext`](#interface-TabStripContext) | constant | ×2 | ×3 |  | `src/frontend/features/navigation/tabs.ts:221` |
| [`TabStripValue`](#interface-TabStripValue) | interface | ×2 | ×2 | Tab state and actions shared by the top bar's tab picker. | `src/frontend/features/navigation/tabs.ts:204-220` |
| [`nextTab`](#interface-nextTab) | function | ×2 | ×6 | A fresh chat tab with `config` over the default tab config. | `src/frontend/features/navigation/tabs.ts:21-23` |
| [`tabLabel`](#interface-tabLabel) | function | ×2 | ×2 | Activity description of `tab` for screen readers; a chat and the scratch canvas show their latest mode label. | `src/frontend/features/navigation/tabs.ts:185-195` |
| [`TabPeek`](#interface-TabPeek) | interface | ×1 | ×1 | The tab the tab picker previews and the box in its card the tab is scaled into. | `src/frontend/features/navigation/tabs.ts:198-201` |
| [`filesOfTabs`](#interface-filesOfTabs) | function | ×1 | ×1 | The paths of the files `tabs` hold: a tab holds its file item's file whether or not its editor is open, until the tab… | `src/frontend/features/navigation/tabs.ts:125-131` |
| [`opensBesideWorkbench`](#interface-opensBesideWorkbench) | function | ×1 | ×1 | Whether `item` opens in a new tab, not in `active`: an image from a LaTeX workbench tab, so its Neovim session and… | `src/frontend/features/navigation/tabs.ts:74-77` |
| [`parseSavedTabs`](#interface-parseSavedTabs) | function | ×1 | ×1 | The tabs `raw` (a `JSON.stringify(SavedTabs)`) holds with current config defaults, or null when it holds none or is… | `src/frontend/features/navigation/tabs.ts:104-122` |
| [`relocatedTab`](#interface-relocatedTab) | function | ×1 | ×1 | `tab` with its project references moved from `oldSlug` to `newSlug`, or `tab` itself when it has none. A file in the… | `src/frontend/features/navigation/tabs.ts:26-46` |
| [`renamedTab`](#interface-renamedTab) | function | ×1 | ×1 | `tab` with its file item moved from `oldPath` to `newPath` after a rename, or `tab` itself. A workbench item keeps its… | `src/frontend/features/navigation/tabs.ts:51-56` |
| [`tabAfterClosing`](#interface-tabAfterClosing) | function | ×1 | ×1 | Id of the tab that takes over when `id` closes: the one before it, else the new first tab. | `src/frontend/features/navigation/tabs.ts:160-163` |
| [`tabLocation`](#interface-tabLocation) | function | ×1 | ×1 | Describe the visible surface, not a background item retained by the tab; `shownName` resolves project display names. | `src/frontend/features/navigation/tabs.ts:166-182` |
| [`tabShowingItem`](#interface-tabShowingItem) | function | ×1 | ×1 | The tab already showing file `item` or Pi thread `item`, the active one first: opening it again switches there instead… | `src/frontend/features/navigation/tabs.ts:92-98` |
| [`tabsAfterRemoval`](#interface-tabsAfterRemoval) | function | ×1 | ×1 | `tabs` without the ones showing the deleted `path`, and the tab to show: `activeId` while it stays, else the nearest… | `src/frontend/features/navigation/tabs.ts:144-157` |
| [`texBufferShown`](#interface-texBufferShown) | function | ×1 | ×1 | `tab` showing the file at `path` as another buffer of its workbench item: the editor session, chat and project folder… | `src/frontend/features/navigation/tabs.ts:67-71` |
| [`texProjectTab`](#interface-texProjectTab) | function | ×1 | ×1 | The tab to show LaTeX file `item` in as another buffer: a workbench tab whose project folder holds it, the active one… | `src/frontend/features/navigation/tabs.ts:59-64` |
| [`SavedTabs`](#interface-SavedTabs) | interface | ×0 | ×0 | Open tabs saved across a reload of this browser tab. | `src/frontend/features/navigation/tabs.ts:101` |
| [`showsRemoved`](#interface-showsRemoved) | function | ×0 | ×0 | Whether `tab` shows the deleted `path` (a file or a folder): its file item lies inside it, or it is a workbench of a… | `src/frontend/features/navigation/tabs.ts:134-138` |

<a id="interface-TabStripContext"></a>

**`TabStripContext`** · `src/frontend/features/navigation/tabs.ts:221` · constant · ×2 files · ×3 uses

```ts
export const TabStripContext
```

<a id="interface-TabStripValue"></a>

**`TabStripValue`** · `src/frontend/features/navigation/tabs.ts:204-220` · interface · ×2 files · ×2 uses

```ts
export interface TabStripValue
```

Tab state and actions shared by the top bar's tab picker.

<a id="interface-nextTab"></a>

**`nextTab`** · `src/frontend/features/navigation/tabs.ts:21-23` · function · ×2 files · ×6 uses

```ts
export function nextTab(config?: Partial<TabConfig>): Tab
```

A fresh chat tab with `config` over the default tab config.

<a id="interface-tabLabel"></a>

**`tabLabel`** · `src/frontend/features/navigation/tabs.ts:185-195` · function · ×2 files · ×2 uses

```ts
export function tabLabel(tab: Tab, modeLabel: string | undefined, shownName: ShownName): string
```

Activity description of `tab` for screen readers; a chat and the scratch canvas show their latest mode label.

<a id="interface-TabPeek"></a>

**`TabPeek`** · `src/frontend/features/navigation/tabs.ts:198-201` · interface · ×1 files · ×1 uses

```ts
export interface TabPeek
```

The tab the tab picker previews and the box in its card the tab is scaled into.

<a id="interface-filesOfTabs"></a>

**`filesOfTabs`** · `src/frontend/features/navigation/tabs.ts:125-131` · function · ×1 files · ×1 uses

```ts
export function filesOfTabs(tabs: readonly Tab[]): Set<string>
```

The paths of the files `tabs` hold: a tab holds its file item's file whether or not its editor is open, until the tab closes or takes another item. Reads the held item, shown or not.

<a id="interface-opensBesideWorkbench"></a>

**`opensBesideWorkbench`** · `src/frontend/features/navigation/tabs.ts:74-77` · function · ×1 files · ×1 uses

```ts
export function opensBesideWorkbench(active: Tab | undefined, item: WorkspaceItem): boolean
```

Whether `item` opens in a new tab, not in `active`: an image from a LaTeX workbench tab, so its Neovim session and unsaved buffers survive.

<a id="interface-parseSavedTabs"></a>

**`parseSavedTabs`** · `src/frontend/features/navigation/tabs.ts:104-122` · function · ×1 files · ×1 uses

```ts
export function parseSavedTabs(raw: string | null): SavedTabs | null
```

The tabs `raw` (a `JSON.stringify(SavedTabs)`) holds with current config defaults, or null when it holds none or is malformed.

<a id="interface-relocatedTab"></a>

**`relocatedTab`** · `src/frontend/features/navigation/tabs.ts:26-46` · function · ×1 files · ×1 uses

```ts
export function relocatedTab(tab: Tab, oldSlug: string, newSlug: string): Tab
```

`tab` with its project references moved from `oldSlug` to `newSlug`, or `tab` itself when it has none. A file in the project's workbench folder moves with it. Reads the held item, shown or not.

<a id="interface-renamedTab"></a>

**`renamedTab`** · `src/frontend/features/navigation/tabs.ts:51-56` · function · ×1 files · ×1 uses

```ts
export function renamedTab(tab: Tab, oldPath: string, newPath: string): Tab
```

`tab` with its file item moved from `oldPath` to `newPath` after a rename, or `tab` itself. A workbench item keeps its editor session. Reads the held item, shown or not.

<a id="interface-tabAfterClosing"></a>

**`tabAfterClosing`** · `src/frontend/features/navigation/tabs.ts:160-163` · function · ×1 files · ×1 uses

```ts
export function tabAfterClosing(tabs: Tab[], id: string): string
```

Id of the tab that takes over when `id` closes: the one before it, else the new first tab.

<a id="interface-tabLocation"></a>

**`tabLocation`** · `src/frontend/features/navigation/tabs.ts:166-182` · function · ×1 files · ×1 uses

```ts
export function tabLocation(tab: Tab, shownName: ShownName)
```

Describe the visible surface, not a background item retained by the tab; `shownName` resolves project display names.

<a id="interface-tabShowingItem"></a>

**`tabShowingItem`** · `src/frontend/features/navigation/tabs.ts:92-98` · function · ×1 files · ×1 uses

```ts
export function tabShowingItem(tabs: Tab[], item: WorkspaceItem, activeId: string): Tab | undefined
```

The tab already showing file `item` or Pi thread `item`, the active one first: opening it again switches there instead of duplicating it. Reads the held item, shown or not.

<a id="interface-tabsAfterRemoval"></a>

**`tabsAfterRemoval`** · `src/frontend/features/navigation/tabs.ts:144-157` · function · ×1 files · ×1 uses

```ts
export function tabsAfterRemoval(tabs: Tab[], path: string, activeId: string, fresh: () => Tab): { tabs: Tab[]; activeId: string }
```

`tabs` without the ones showing the deleted `path`, and the tab to show: `activeId` while it stays, else the nearest remaining tab before it, else the first.
A tab holding it hidden behind its chat stays and lets go of it. Every tab gone leaves `fresh` alone.

<a id="interface-texBufferShown"></a>

**`texBufferShown`** · `src/frontend/features/navigation/tabs.ts:67-71` · function · ×1 files · ×1 uses

```ts
export function texBufferShown(tab: Tab, path: string): Tab
```

`tab` showing the file at `path` as another buffer of its workbench item: the editor session, chat and project folder carry on.

<a id="interface-texProjectTab"></a>

**`texProjectTab`** · `src/frontend/features/navigation/tabs.ts:59-64` · function · ×1 files · ×1 uses

```ts
export function texProjectTab(tabs: Tab[], item: WorkspaceItem, activeId: string): Tab | undefined
```

The tab to show LaTeX file `item` in as another buffer: a workbench tab whose project folder holds it, the active one first. Reads the held item, shown or not.

<a id="interface-SavedTabs"></a>

**`SavedTabs`** · `src/frontend/features/navigation/tabs.ts:101` · interface · ×0 files · ×0 uses

```ts
export interface SavedTabs
```

Open tabs saved across a reload of this browser tab.

<a id="interface-showsRemoved"></a>

**`showsRemoved`** · `src/frontend/features/navigation/tabs.ts:134-138` · function · ×0 files · ×0 uses

```ts
export function showsRemoved(tab: Tab, path: string): boolean
```

Whether `tab` shows the deleted `path` (a file or a folder): its file item lies inside it, or it is a workbench of a LaTeX project folder inside it.
