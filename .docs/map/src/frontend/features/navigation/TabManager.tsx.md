# `src/frontend/features/navigation/TabManager.tsx`

Owns the app's open tabs: opens, closes, switches and restores them, and decides which tab shows an item.

A tab's content mounts once the tab is first in front or previewed and then stays mounted, so chats and editors keep running in the background, while the app's chrome (sidebar and pickers) is rendered once for the tab in front. The app shell drives it through an imperative handle, and the tab picker through a shared tab strip context. As the place where the ways to open something meet, it also starts the performance records of what the user waits for.

Consumes:
- The pure tab rules in the sibling tab logic module
- File removal announcements from this or another device
- A render function for the chrome that places the tab stack
- The tabs whose content also shows outside them (busy tabs)
- Whether a thread's live state is loaded, which decides between the records `return_session` and `open_session`

Provides:
- A stable per-tab context with that tab's state and actions, and a separate one for the chrome bound to the front tab
- Item placement: switch to a tab already holding the item, else a new tab beside a LaTeX workbench for images, else the tab holding that LaTeX project, else the front tab; a busy tab and an agent chat receiving a workbench item get a new tab instead
- A chat shown in the tab the caller names; another chat resets the tab's enabled tools
- Open tabs follow moved chats, projects and files
- An announcement when the last tab holding a file lets go of it
- Tab shortcuts: Alt+T opens, Alt+W closes, Tab and Shift+Tab cycle outside text fields and file trees
- The start of `switch_tab` (which it also ends), `open_session`, `return_session`, `open_chat`, `open_file`, `open_diff` (a folder diff) and `open_board`; the views end all but the first
- `onTabsRestored` once the saved tabs are in place

Invariants:
- The active tab id always names an open tab: tabs and active id are one store and are set together
- At least one tab is always open
- Content shown once stays mounted until its tab closes or shows another chat
- Each tab's action set must stay stable while the tab shows the same chat: consumers use the actions as effect dependencies
- A record starts before the state update that shows its content, never in a passive effect: a view with cached content marks its end in the same commit
- Restoring saved tabs, removing a deleted file's tab and following a move or rename start no record
- The first commit holds a placeholder tab: what opens something at startup waits for `onTabsRestored`, else it is lost when the stored tabs replace the placeholder
- The effect that calls `onTabsRestored` stays below the one that calls `onActiveTabChange`, so the listener already knows the tab in front

State:
- Open tabs and the active tab in sessionStorage under `gigachad:tabs`, suffixed per preview
- Mode labels, last activity and which tabs were shown so far in memory only

Facts:
- A restored tab not shown yet (and not busy) is only its `Tab` record, so whatever must hold for every tab works on the tabs, never inside their content
- A running record holds back the sending of all records for up to 60 s, so starting one for something opened cancels the earlier ones of sessions, chats, files, diffs and boards
- An item whose view ends no record (a plugin, a changelog, an architecture, a task) starts at most `switch_tab`
- Hidden tabs are kept with `display: none`, so showing one lays its subtree out again
- A change of its own state, the tab preview included, calls the chrome render function again
- Previewing a restored tab that was never opened mounts its whole content at once
- A picker preview scales the live background tab over the preview box every animation frame, reading layout each frame
- The set of shown tabs grows while rendering, so a tab's content is in the commit that starts its dissolve
- Saved tabs are restored in a layout effect, because the server renders the initial tab
- A tab's subtree is keyed by its chat id
- `MAIN_OPENED_EVENT` is sent for what the user opened in a tab, not for a rename or a first save

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/components/ui/CommandPicker.tsx`](../../components/ui/CommandPicker.tsx.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](../../components/ui/snap-view/openViews.ts.md)
- [`src/frontend/contexts/ProjectContext.tsx`](../../contexts/ProjectContext.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/factory/items.ts`](../factory/items.ts.md)
- [`src/frontend/features/navigation/itemKinds.ts`](itemKinds.ts.md)
- [`src/frontend/features/navigation/tabs.ts`](tabs.ts.md)
- [`src/frontend/features/navigation/useWorkspaceSwitch.ts`](useWorkspaceSwitch.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/historyFile.ts`](../../lib/domain/historyFile.ts.md)
- [`src/frontend/lib/findInPage.ts`](../../lib/findInPage.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../lib/perf/index.ts.md)
- [`src/frontend/lib/store.ts`](../../lib/store.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TabManager`](#interface-TabManager) | function | ×1 | ×2 |  | `src/frontend/features/navigation/TabManager.tsx:190-476` |
| [`TabManagerHandle`](#interface-TabManagerHandle) | interface | ×1 | ×1 |  | `src/frontend/features/navigation/TabManager.tsx:42-56` |

<a id="interface-TabManager"></a>

**`TabManager`** · `src/frontend/features/navigation/TabManager.tsx:190-476` · function · ×1 files · ×2 uses

```tsx
export function TabManager({ children, chrome, busyTabs = "", onTabsChange, onCloseTab, onActiveTabChange, onTabsRestored, defaultConfig = DEFAULT_TAB_CONFIG, ref }: TabManagerProps)
```

<a id="interface-TabManagerHandle"></a>

**`TabManagerHandle`** · `src/frontend/features/navigation/TabManager.tsx:42-56` · interface · ×1 files · ×1 uses

```tsx
export interface TabManagerHandle
```
