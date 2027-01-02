# `src/frontend/features/navigation/TabManager.tsx`

Owns the app's open tabs: opens, closes, switches and restores them, and decides which tab shows an item.

A tab's content mounts once the tab is first in front or previewed and then stays mounted, so chats and editors keep running in the background, while the app's chrome (sidebar and pickers) is rendered once for the tab in front. The app shell drives it through an imperative handle, and the tab picker through a shared tab strip context. As the place where the ways to open something meet, it also has an editor's unsaved text stored before a tab shows something else, and starts the performance records of what the user waits for.

Consumes:
- The pure tab rules in the sibling tab logic module
- The per-kind table of tab items, which names the record that starts when an item opens
- File removal announcements from this or another device
- A render function for the chrome that places the tab stack
- The tabs whose content also shows outside them (busy tabs)
- An `isReplyStreaming` callback: whether a reply streams into a tab's chat
- A `saveUnsavedText` callback given an item's `savedItemId` or a tab's id: it stores what the open editors there hold unsaved, answers null without such an editor and false when it could not store
- The window state of `lib/storage`, which keeps the tabs across a reload
- Whether a thread's live state is loaded, which decides between the records `return_session` and `open_session`

Provides:
- A stable per-tab context with that tab's state and actions, and a separate one for the chrome bound to the front tab
- Item placement: switch to a tab already holding the item, else a new tab beside a LaTeX workbench for images, else the tab holding that LaTeX project, else the front tab
- A new tab instead of the front one when it is busy, for a canvas over another kind of item, and for a workbench item over an agent chat
- A chat that some tab holds with a reply streaming into it is shown in that tab, brought to the front, even when the caller named another tab or that tab is busy
- Any other chat is shown in the tab the caller names, or in a new tab when that tab is busy or showing it there would stop a streaming reply; a chat new to the tab resets its enabled tools
- Before `showItem` replaces the front tab's item, or `showChat` covers it, the item's unsaved text is stored; another chat in `showChat` stores that of every editor of the tab
- Text that cannot be stored keeps the tab, and the item or chat opens in a new one; a chat whose reply streams in that tab is instead only brought to the front
- `attachDocument` first stores the unsaved text of the document tab's editors, and attaches nothing when that is refused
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
- Open tabs and the active tab under `gigachad:tabs` in the window state of `lib/storage`: per browser tab in a browser, across restarts in the desktop app
- Last activity and which tabs were shown so far in memory only

Facts:
- A replacement by `showItem` or `showChat` that waits for a save is dropped when the user picks something else, switches tab or the tab's item path changes meanwhile; `attachDocument`'s wait has no such check
- `showChat` saves also for the tab's own chat, as the chat then covers the editor
- A second tab with a chat whose reply still streams would never receive that reply, hence `showChat` goes to the streaming tab
- Another architecture item of the same project replaces without saving and keeps the held item
- A tab's own actions (`setWorkspaceItem`, `hideItem`, `dropItem`) and closing a tab do not wait for a save here
- A restored tab not shown yet (and not busy) is only its `Tab` record, so whatever must hold for every tab works on the tabs, never inside their content
- A running record holds back the sending of all records, those started here for up to 60 s, so starting one for something opened cancels the earlier ones of sessions, chats, files, diffs and boards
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
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/navigation/itemKinds.ts`](itemKinds.ts.md)
- [`src/frontend/features/navigation/tabs.ts`](tabs.ts.md)
- [`src/frontend/features/navigation/useWorkspaceSwitch.ts`](useWorkspaceSwitch.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useStore.ts`](../../hooks/useStore.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/historyFile.ts`](../../lib/domain/historyFile.ts.md)
- [`src/frontend/lib/findInPage.ts`](../../lib/findInPage.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../lib/perf/index.ts.md)
- [`src/frontend/lib/storage.ts`](../../lib/storage.ts.md)
- [`src/frontend/lib/store.ts`](../../lib/store.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TabManager`](#interface-TabManager) | function | ×1 | ×2 |  | `src/frontend/features/navigation/TabManager.tsx:179-508` |
| [`TabManagerHandle`](#interface-TabManagerHandle) | interface | ×1 | ×1 |  | `src/frontend/features/navigation/TabManager.tsx:44-58` |

<a id="interface-TabManager"></a>

**`TabManager`** · `src/frontend/features/navigation/TabManager.tsx:179-508` · function · ×1 files · ×2 uses

```tsx
export function TabManager({ children, chrome, busyTabs = "", isReplyStreaming, onTabsChange, onCloseTab, onActiveTabChange, onTabsRestored, defaultConfig = DEFAULT_TAB_CONFIG, saveUnsavedText, ref }: TabManagerProps)
```

<a id="interface-TabManagerHandle"></a>

**`TabManagerHandle`** · `src/frontend/features/navigation/TabManager.tsx:44-58` · interface · ×1 files · ×1 uses

```tsx
export interface TabManagerHandle
```
