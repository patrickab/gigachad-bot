# SnapView

Any content as a window that floats over the app and snaps into the left sidebar, the side panel or a tab.

```tsx
export const plotView = defineSnapView({
  kind: "plot",                       // stored with every open view: never rename it
  noun: "plot",                       // "Close plot", "Float plot"
  icon: ChartLine,
  useTitle: ({ path }) => baseName(path),
  render: ({ path }) => <LazyPlot path={path} />,
  tabItem: ({ path, projectSlug }) => ({ kind: "document", path, projectSlug }), // optional: "Open as tab"
})

openSnapView(plotView, { path, projectSlug })
```

- The app must import the definition at its start (`AppShell`), or a reload does not find the kind again
- `render` fills its box and loads heavy code with `next/dynamic`
- Content that holds unsaved text names `save`: the close buttons of a window and a panel tab (`closeSavedView`) and the grip of a canvas in the sidebar run it first, and the view stays when it is refused. A canvas that loses its place in the sidebar to another view waits unseen for its save and becomes a window when that is refused. `closeView` itself never saves
- Closed or taken out of the side panel, a view leaves the panel as it was before the view came to its front
- Moving between window, sidebar and side panel never remounts the content: an embedded page keeps its state. This relies on `Element.moveBefore`; a browser without it reloads embedded pages. "Open as tab" renders the tab's own surface anew
- The content lies outside every tab: `useTabId()` is null there, and `useTab()` throws
- `path` identifies the view within its kind and project. Set `showsFile: false` when it is no file
- `hasLedge` is for content that is either large in a tab or in the left sidebar, like the canvas: its `Ledge` (drag sideways or tap) takes it to the other place. Nothing floats it: it closes in the sidebar when another view that is no tool docks there
- A surface that shows the same content offers `FloatViewButton` (`app/_components`) or a `PinnedPanel` with `detach`

## A tool of the sidebar

`sidebarTool: { order, scope, altKey }` makes a kind a **mode** (`sidebarTools.ts`): its list in the left sidebar with everything opened from it. `keepsInbox` leaves the inbox of sessions above that list. `companion` names a view that opens with the mode and outlasts the first Escape, which closes the other pages; each tab has its own. `isOfferedToSession` answers false when the tool has nothing for the session in front: `toggleMode`, and so its Alt key, then opens it only for a project, while `enterMode` and `openSidebarTool` do not ask.

| Region | Holds | Opened with |
|---|---|---|
| Navigator (left sidebar) | the mode's list | `enterMode`, `toggleMode` |
| Stage (middle, over the chat) | one large view, a `CenterCard` like a session's diff: it slides in and back, its content stays until it is gone. A kind with `isBarless` has no bar there, except on touch | `showStage` |
| Inspector (side panel) | details of what was picked | `showContent` |

- `scope` decides where its button is: `project` in the project's strip (factory, findings), `settings` in the settings menu (memory, zettelkasten, scheduled tasks), `composer` has none: the repo name in a session's composer opens it (repo map)
- One way out: `leaveMode` closes the list and all views opened from it (`OpenView.mode`) and puts the sidebar back. A page taken out as a window stays
- Each tab has its own mode, with its own pages of it: two tabs may show the same one. The sidebar follows the tab in front
- A project's mode shows that project (`repo` of its view), or the session in front while it belongs to it.
- `ModeKeys` is the keyboard: Alt+`altKey` toggles, arrows walk the list, Escape closes the pages beside a stage, the stage, then the mode, then what the tab shows (`stepOutOfTab`: a workbench or notebook saves and closes). Its Escape is heard last, after menus, windows and a running turn

- Its button or shortcut opens it in the sidebar. Escape, its shortcut or the sidebar's button in the top bar (`SidebarToggleButton`) closes it: the sidebar has no head, and a tool never floats
- One tool takes the place of another, which closes and later opens again at its `path`. Any other view in the sidebar, e.g. a canvas, is covered and returns once the tool leaves
- Its content is made of `components/ui/Library.tsx` (search, sections, cards) and `ListRow.tsx`, a page to edit of `EditorPage.tsx`
- It opens tabs with `useOpenItem()`

## Views and workspaces

- **View**: one thing to look at, defined once with `defineSnapView`
- **Workspace**: a tab. Its center is one view, its side panel holds what was opened beside it
- **Overview**: a view with a shortcut or a button. An entry opens beside the workspace in front

Every view with a `render` can fill a tab: `viewTabItem` makes the item, `TabView` shows it. A kind with a surface of its own (canvas, document, workbench, plugin) names it in `tabItem`. In a tab the view's `id` belongs to no open view, yet `navigateView`, `closeView` and `useIsContentShown` work with it.

## Overview left, content right

The app's pattern for anything one browses: a tool of the sidebar lists the entries, and a click opens one beside the tab in front (`content.ts`).

- The overview's kind has a `sidebarTool`, the entry's own kind has none. The overview calls `showContent(entryView, { path, title })`
- The next entry takes the place of the last one, until that is taken out as a window
- `useShownContent(entryView)` is the `path` on screen: the overview brightens that entry (`isShown` of `ListRow` and `LibraryCard`)
- An overview reads again only while `useIsToolShown(id)`, a page only while `useIsContentShown(id)` (also false behind another tab of the side panel or in a closed one), both with the `id` of the view `render` gets. `useFactoryRead` and `useFactoryNotices` know the latter by themselves
- Both lie outside every tab. What belongs to the thread in front comes from `features/pi/frontThread.ts`; a page that changes something keeps its thread in its `path`

## Content that must keep living in its tab

The Markdown workbench's document holds unsaved text, which ends with its component. So its tab renders it wherever it shows (`features/workbench/snapWorkbenchView.tsx`):

- The kind has no `render`. The tab renders `OwnSnapContent` with a `SnapSlot` for the time no frame shows it, and opens it with `floatOwnView`
- Closing its window only puts it away (`PUT_AWAY`); `returnView` gives it back to the tab. It ends with the tab
- While put away the tab shows only its chat, without the document's controls. Opening the file again gives it back (`returnClosedView`)
- `TabManager` keeps such a tab mounted and opens other things beside it (`busyTabs`)

| File | Owns |
|---|---|
| `defineSnapView.ts` | The kinds and `openSnapView` |
| `openViews.ts` | Which views are open and where, kept over a reload |
| `SnapContent.tsx` | The one place that renders content, and the slots it moves between |
| `SnapWindows.tsx`, `SnapBar.tsx` | Floating windows, landing shapes, the flight into place |
| `magnet.ts`, `detachDrag.ts` | Snap areas, stretch, resistance, dragging out: the window opens under the pointer and goes on with the same drag |
| `Ledge.tsx` | The grip on the top edge of a view with `hasLedge` |
| `sidebarTools.ts` | The sidebar's tools: opening, closing, taking each other's place |
| `content.ts` | Opening an overview's entry beside the tab in front, and which one is on screen |
| `TabView.tsx` | A view as the center of a tab |
| `SidebarView.tsx` | The view docked in the left sidebar; the side panel's tabs are `features/editor/DockedViews.tsx` |

## The frame's look

- The frame is one rounded card (`frame.ts`): a bar, a straight line, the content. In the sidebar and the side panel the panel is the card. A view with a ledge has no bar
- Content brings no card or margin of its own: `TextDocumentEditor` takes `isFramed`, a PDF lies in a `pdf-flush` element
- The card has the color of a document page. Content that needs the app's background sets it itself, like the canvas
