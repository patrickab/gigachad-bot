# `src/frontend/features/navigation/TabManager.tsx`

Owns the app's open tabs: opens, closes, switches and restores them, and decides which tab shows an item.

A tab's content mounts once the tab is first in front or previewed and then stays mounted, so chats and editors keep running in the background, while the app's chrome (sidebar and pickers) is rendered once for the tab in front. The app shell drives it through an imperative handle, and the tab picker through a shared tab strip context.

Consumes:
- The pure tab rules in the sibling tab logic module for where items go, removals, moves and labels
- File removal announcements from this or another device
- A render function for the chrome that places the tab stack

Provides:
- A stable per-tab context with that tab's state and actions, and a separate one for the chrome bound to the front tab
- Item placement: switch to a tab already holding the file, else a new tab beside a LaTeX workbench for images, else a buffer of the tab holding that LaTeX project, else the front tab
- A chat shown in the tab the caller names, by default the front one; another chat resets the tab's enabled tools
- A tab whose item is closed or dropped is back in its chat's project
- An announcement when the last tab holding a file lets go of it, so state outside the tab such as a notebook's kernel can end
- Tab shortcuts: Alt+T opens, Alt+W closes, Tab and Shift+Tab cycle outside text fields and file trees

Invariants:
- The front tab id always names an open tab: tabs and front tab are set in one batch, and a missing one throws
- At least one tab is always open; closing the last leaves a fresh chat
- Content shown once, in front or in a preview, stays mounted until its tab closes or shows another chat
- Each tab's action set must stay stable while the tab shows the same chat: consumers use the actions as effect dependencies, and fresh closures make two label writers overwrite each other endlessly

State:
- Open tabs and the front tab in sessionStorage under `gigachad:tabs`, so they survive a reload of the browser tab
- Mode labels, last activity and which tabs were shown so far in memory only

Facts:
- `openTab` overwrites the given tab's chat project with its `projectSlug`: a tab opened through it brings a new or saved chat
- A restored tab nobody opened yet has no mounted content: what must hold for every tab (renames, removals, labels) has to work on the tab records
- The set of shown tabs grows while rendering, not in an effect, so a tab's content is in the commit that starts its dissolve or preview
- Saved tabs are restored in a layout effect, not in the initial state, because the server renders the initial tab and would mismatch; a ref keeps Strict Mode's replay from restoring twice
- Removals work on a ref kept ahead of the state, so several in one tick each see the previous result
- A tab's subtree is keyed by its chat id: showing another chat in the tab remounts its content
- A picker preview scales the live background tab over the preview box every animation frame, no copy is rendered

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/components/ui/CommandPicker.tsx`](../../components/ui/CommandPicker.tsx.md)
- [`src/frontend/components/ui/snap-view/openViews.ts`](../../components/ui/snap-view/openViews.ts.md)
- [`src/frontend/contexts/ProjectContext.tsx`](../../contexts/ProjectContext.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/navigation/tabs.ts`](tabs.ts.md)
- [`src/frontend/features/navigation/useWorkspaceSwitch.ts`](useWorkspaceSwitch.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/historyFile.ts`](../../lib/domain/historyFile.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/app/_components/AppShell.tsx`](../../app/_components/AppShell.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TabManager`](#interface-TabManager) | function | ×1 | ×2 |  | `src/frontend/features/navigation/TabManager.tsx:147-406` |
| [`TabManagerHandle`](#interface-TabManagerHandle) | interface | ×1 | ×1 |  | `src/frontend/features/navigation/TabManager.tsx:35-49` |

<a id="interface-TabManager"></a>

**`TabManager`** · `src/frontend/features/navigation/TabManager.tsx:147-406` · function · ×1 files · ×2 uses

```tsx
export function TabManager({ children, chrome, busyTabs = "", onTabsChange, onCloseTab, onActiveTabChange, defaultConfig = DEFAULT_TAB_CONFIG, ref }: TabManagerProps)
```

<a id="interface-TabManagerHandle"></a>

**`TabManagerHandle`** · `src/frontend/features/navigation/TabManager.tsx:35-49` · interface · ×1 files · ×1 uses

```tsx
export interface TabManagerHandle
```
