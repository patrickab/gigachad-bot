# `src/frontend/components/ui`

The web frontend's shared interface parts: buttons, dialogs, popovers, pickers, sidebars, cards and the message editor.

Nearly every feature of the app, on desktop and phone, assembles its views from these parts, so that they look, move and answer the keyboard alike. The parts import nothing from the features using them: the caller supplies the data and reacts to callbacks, with exceptions such as the connection status line and the dictation button, which read the connection state and record speech through shared hooks, and the lost-text messages of `ReplacedTexts.tsx`, which any code raises with a call and the app renders once. Often the caller also holds the value or open state, while a part keeps passing state such as a highlight or a running drag. Some parts keep more: menus and selects hold their own open state, as do disclosure rows the caller does not control; the open branches of trees given a storage key and the chat column's width stay in browser storage, the open floating or docked views are kept per browser tab in a browser and across restarts in the native app, and the lost-text messages stay in memory until the user closes them.

Larger parts are layered on smaller ones. Dialogs are floating windows (`FloatingWindow.tsx`) on `ModalBackdrop.tsx`, which centers them in the app window. Menus of plain actions are `ActionMenu.tsx` on `MenuPopover.tsx`: it keeps the menu inside the window and moves between its rows with the arrow keys. The pickers and selectors with a trigger button open through `PillPopover.tsx`, except the plain dropdown in `StyledSelect.tsx`, which draws its own list, and `CommandPicker.tsx` adds a large preview window over the dimmed page. Board columns and container cards take their fill from their nesting depth in `ElevatedContainer.tsx`, so their callers do not pick a surface colour. Views made of a searchable list of entries and the page of one share their look through `Library.tsx`, `ListRow.tsx` and `EditorPage.tsx`. `FindBar.tsx` is the app's own find bar on Ctrl/Cmd+F, used in place of the browser's everywhere but in terminals. `snap-view/` shows content as a window floating over the app that snaps into the sidebar, the side panel or a tab, without remounting it on the way.

The center between the two sidebars is either wide enough to work in or a sidebar takes its place whole. `center.ts` holds what the sidebars, the side panel, the top bar and the workbench share about that, and `CenterCard.tsx` slides a full view over the center of a tab while the surface beneath keeps its layout.

## Boundaries

- Imports nothing from `features/` or `app/`; the message box's formulas take their single-dollar rule and KaTeX loading from `src/frontend/components/content/markdown`
- Some state that several features read is defined here and supplied from outside: the sidebars' and side panel's hold on the center (`center.ts`) is set by the navigation, the file panel and the workbench too
- Any feature, app page or content viewer of the frontend may use these parts
- The data table's props are a contract with plugins already written: add to them, never rename (`DataTable.tsx`)

## Where to change

- Change how the finders built on the shared picker highlight rows, handle keys or show their preview, and how those that search without filtering their rows themselves do so: `src/frontend/components/ui/CommandPicker.tsx`
- Change how floating views are dragged and snap into the sidebar, side panel or a tab: `src/frontend/components/ui/snap-view`
- Change the send, stop or dictation button of the message box, or how its draft is edited and coloured: `src/frontend/components/ui/Composer.tsx`, `src/frontend/components/ui/ComposerEditor.tsx`, `src/frontend/components/ui/composerEditor`
- Change nested lists: the sidebar, session and diff trees, or the factory's plan and docs trees, which are drawn separately: `src/frontend/components/ui/TreeGuides.tsx`, `src/frontend/components/ui/file-tree`
- Change when a sidebar or panel takes the center's place, or how far it gives way to a pull: `src/frontend/components/ui/SidePanel.tsx`, `src/frontend/components/ui/center.ts`
- Change the surface colours and depth of cards, panels and columns: `src/frontend/components/ui/ElevatedContainer.tsx`, `src/frontend/components/ui/PillPopover.tsx`, `src/frontend/components/ui/SidePanel.tsx`

## Parent

- [`src/frontend/components/`](../components.md)

## Contents

| Name                                                   | Description |
| ------------------------------------------------------ | --- |
| [`composerEditor/`](ui/composerEditor.md)              | Editor extensions for markdown text fields: colours, rendered formulas and typing aids while text is written. |
| [`file-tree/`](ui/file-tree.md)                        | The shared tree widget for projects, files, sessions and diffs, with its open branches and in-place renaming. |
| [`snap-view/`](ui/snap-view.md)                        | Lets views float as windows or dock in the sidebar, side panel or a tab, keeping their content as they move. |
| [`top-bar/`](ui/top-bar.md)                            | The floating toolbar over a tab's content, which shrinks or turns into a card so it does not cover the conversation. |
| [`ActionMenu.tsx`](ui/ActionMenu.tsx.md)               | A menu of plain actions at its trigger: it stays inside the window, opens with its first row focused and moves between… |
| [`AmbientCopy.tsx`](ui/AmbientCopy.tsx.md)             | Shows the app's animated background inside a floating window, lined up with the background around it. |
| [`ArchitectureIcon.tsx`](ui/ArchitectureIcon.tsx.md)   | The icon for architecture views: a gridded plane over two plain ones, drawn in lucide's style. |
| [`BoardColumn.tsx`](ui/BoardColumn.tsx.md)             | A kanban board column: a framed header with title and count over a scrolling list of cards. |
| [`CenterCard.tsx`](ui/CenterCard.tsx.md)               | A full view over the center of a tab: a card of its own with the usual gap around it, which slides in from the right… |
| [`Collapse.tsx`](ui/Collapse.tsx.md)                   | Wrapper that eases its content open and shut, the app's shared expand/collapse motion. |
| [`CommandPicker.tsx`](ui/CommandPicker.tsx.md)         | The search-list-and-preview picker behind the app's finders, opened by a button or a shortcut. |
| [`Composer.tsx`](ui/Composer.tsx.md)                   | The message card users type prompts into, with its dictation and send/stop buttons. |
| [`ComposerEditor.tsx`](ui/ComposerEditor.tsx.md)       | The text editor inside the desktop message composers: a growing markdown field with highlighting and live math. |
| [`ComposerMicButton.tsx`](ui/ComposerMicButton.tsx.md) | Dictation button of a message box, with the live transcript shown above it. |
| [`ConnectionStatus.tsx`](ui/ConnectionStatus.tsx.md)   | Small status line telling the user the backend connection is connecting, reconnecting or offline. |
| [`ContainerCard.tsx`](ui/ContainerCard.tsx.md)         | A collapsible card in a board column that groups other cards, with title, progress and meta line. |
| [`CoverCenterButton.tsx`](ui/CoverCenterButton.tsx.md) | Lets what lies in the left sidebar take the center's place, and gives it back. |
| [`DataTable.tsx`](ui/DataTable.tsx.md)                 | Sortable, filterable table over plain records, offered to plugin pages as their table. |
| [`Dialog.tsx`](ui/Dialog.tsx.md)                       | A yes/no question in a small dialog window, asked before a destructive action. |
| [`Disclosure.tsx`](ui/Disclosure.tsx.md)               | The app's fold-out row with a chevron, and a static row that lines up with it. |
| [`DocumentLoadState.tsx`](ui/DocumentLoadState.tsx.md) | The loading placeholder and the load error with Retry that document views show. |
| [`EditorPage.tsx`](ui/EditorPage.tsx.md)               | Layout of a page for editing one entry in place: title, properties, sections and a notice. |
| [`ElevatedContainer.tsx`](ui/ElevatedContainer.tsx.md) | A surface that gets a brighter fill the deeper it is nested, giving cards and panels consistent depth. |
| [`ErrorBoundary.tsx`](ui/ErrorBoundary.tsx.md)         | Catches a crash while drawing a part of the app and shows a message with a reload button in its place. |
| [`ErrorText.tsx`](ui/ErrorText.tsx.md)                 | Small red line for an error message, announced to screen readers; nothing when there is no error. |
| [`Field.tsx`](ui/Field.tsx.md)                         | A form control with a small caption above it, in a regular and a compact spacing. |
| [`FindBar.tsx`](ui/FindBar.tsx.md)                     | The app's own find-in-page bar on Ctrl or Cmd+F, which replaces the browser's. |
| [`FloatingWindow.tsx`](ui/FloatingWindow.tsx.md)       | The app's modal window with its shared header, and the animated panel that gives floating windows their look. |
| [`IconButton.tsx`](ui/IconButton.tsx.md)               | The app's small square icon-only button with hover, focus and disabled looks. |
| [`InlineConfirm.tsx`](ui/InlineConfirm.tsx.md)         | One-line yes/no question shown in place of a dialog, e.g. before deleting a row. |
| [`InlineText.tsx`](ui/InlineText.tsx.md)               | Text the user edits in place: click to edit, Enter or leaving saves, Escape cancels. |
| [`Library.tsx`](ui/Library.tsx.md)                     | Shared look of a searchable list of entries in folding sections, for the sidebar and wide windows. |
| [`ListRow.tsx`](ui/ListRow.tsx.md)                     | One-line entry of a sidebar list with state dot, title, details and hover actions. |
| [`MenuPopover.tsx`](ui/MenuPopover.tsx.md)             | A button with a dropdown menu that closes on an outside press or Escape and flips upward when space is short. |
| [`Meter.tsx`](ui/Meter.tsx.md)                         | Thin progress bar filled to a given percentage. |
| [`ModalBackdrop.tsx`](ui/ModalBackdrop.tsx.md)         | The fading, dimmed full-window layer behind dialogs, floating windows and picker previews. |
| [`PanelToggleButton.tsx`](ui/PanelToggleButton.tsx.md) | Icon button that opens or closes a side panel, its icon and name following side and state. |
| [`PillPopover.tsx`](ui/PillPopover.tsx.md)             | A pill-shaped button that opens an animated panel above or below it; the base of the app's pickers. |
| [`PillTabs.tsx`](ui/PillTabs.tsx.md)                   | A row of pill buttons to choose one option, usable as plain toggles or as accessible tabs. |
| [`PopoverSelector.tsx`](ui/PopoverSelector.tsx.md)     | A dropdown to pick one item from a list, with optional category tabs, footer and a settings view. |
| [`ReplacedTexts.tsx`](ui/ReplacedTexts.tsx.md)         | Messages with the user's text that a file does not hold, to copy it from: another writer changed the same lines, or a… |
| [`SaveAsModal.tsx`](ui/SaveAsModal.tsx.md)             | Small dialog asking for one name, e.g. to save a chat; Enter submits. |
| [`SelectionCard.tsx`](ui/SelectionCard.tsx.md)         | Floating card beside selected text, closed by Escape or a press outside. |
| [`SessionCard.tsx`](ui/SessionCard.tsx.md)             | Entry of one agent session or chat in a picker: state, title, age and place or search snippet. |
| [`SessionDot.tsx`](ui/SessionDot.tsx.md)               | The dot of a session's state, the same wherever a session or its work shows: a pulsing dot for what goes on, a still… |
| [`SidePanel.tsx`](ui/SidePanel.tsx.md)                 | The app's sidebar: a floating card at a window edge that eases open, can be dragged wider, and scrolls. |
| [`SidebarTakeover.tsx`](ui/SidebarTakeover.tsx.md)     | Lets the view in front fill the app's left sidebar while it is on screen, e.g. a diff with its file list. |
| [`Skeleton.tsx`](ui/Skeleton.tsx.md)                   | Shimmering placeholder block shown where content is still loading. |
| [`Spinner.tsx`](ui/Spinner.tsx.md)                     | Centred loading sign for a window's content. |
| [`StatusDot.tsx`](ui/StatusDot.tsx.md)                 | The small coloured dot showing whether something is idle, working, waiting on the user, done or failed. |
| [`StyledSelect.tsx`](ui/StyledSelect.tsx.md)           | The app's own dropdown select, as a boxed form field or as plain inline text. |
| [`Switch.tsx`](ui/Switch.tsx.md)                       | The app's on/off switch for settings. |
| [`ToolbarButtons.tsx`](ui/ToolbarButtons.tsx.md)       | Parts of an icon toolbar: separator, tool button and undo and redo buttons. |
| [`TreeGuides.tsx`](ui/TreeGuides.tsx.md)               | Drawing parts of the compact tree lists: connecting lines, row marks and aligned value columns. |
| [`UnfoldingTools.tsx`](ui/UnfoldingTools.tsx.md)       | A toolbar button that unfolds further tools sideways, for those rarely needed. |
| [`ViewSwitch.tsx`](ui/ViewSwitch.tsx.md)               | Segmented switch between a few views or modes, one pressed button per option. |
| [`WorktreesIcon.tsx`](ui/WorktreesIcon.tsx.md)         | The icon for git worktrees: one node branching into three, drawn in lucide's style. |
| [`center.ts`](ui/center.ts.md)                         | The room of the center between the two sidebars: it is wide enough to work in, or a sidebar takes its place whole. |
| [`columnResize.tsx`](ui/columnResize.tsx.md)           | Lets the user drag the chat column's width by the side edges of its cards and remembers it. |
| [`controlClasses.ts`](ui/controlClasses.ts.md)         | Style classes that give fields and buttons one look across the app. |
| [`pages.ts`](ui/pages.ts.md)                           | Style classes of the pages that editors, previews and notebooks lie on. |

## Imports from

- [`src/frontend/components/content/markdown/`](content/markdown.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
- [`src/frontend/lib/perf/`](../lib/perf.md)
- [`src/frontend/lib/settings/`](../lib/settings.md)
- [`src/frontend/packages/chat-ui/src/`](../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/app/`](../app.md)
- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/app/m/canvas/`](../app/m/canvas.md)
- [`src/frontend/app/share/`](../app/share.md)
- [`src/frontend/components/content/`](content.md)
- [`src/frontend/components/content/markdown/`](content/markdown.md)
- [`src/frontend/components/content/passages/`](content/passages.md)
- [`src/frontend/components/content/pdf/`](content/pdf.md)
- [`src/frontend/components/diagram/`](diagram.md)
- [`src/frontend/features/chat/`](../features/chat.md)
- [`src/frontend/features/chat/messages/`](../features/chat/messages.md)
- [`src/frontend/features/conversation/`](../features/conversation.md)
- [`src/frontend/features/conversation/composer/`](../features/conversation/composer.md)
- [`src/frontend/features/conversation/preview/`](../features/conversation/preview.md)
- [`src/frontend/features/conversation/tools/`](../features/conversation/tools.md)
- [`src/frontend/features/editor/`](../features/editor.md)
- [`src/frontend/features/editor/architecture/`](../features/editor/architecture.md)
- [`src/frontend/features/editor/canvas/`](../features/editor/canvas.md)
- [`src/frontend/features/editor/canvas/attachments/`](../features/editor/canvas/attachments.md)
- [`src/frontend/features/editor/canvas/camera/`](../features/editor/canvas/camera.md)
- [`src/frontend/features/editor/canvas/diagram/`](../features/editor/canvas/diagram.md)
- [`src/frontend/features/editor/canvas/ink/`](../features/editor/canvas/ink.md)
- [`src/frontend/features/editor/diff/`](../features/editor/diff.md)
- [`src/frontend/features/editor/pdf/`](../features/editor/pdf.md)
- [`src/frontend/features/factory/`](../features/factory.md)
- [`src/frontend/features/factory/panel/`](../features/factory/panel.md)
- [`src/frontend/features/factory/panel/planGraph/`](../features/factory/panel/planGraph.md)
- [`src/frontend/features/factory/panel/setup/`](../features/factory/panel/setup.md)
- [`src/frontend/features/latex/`](../features/latex.md)
- [`src/frontend/features/latex/present/`](../features/latex/present.md)
- [`src/frontend/features/memory/`](../features/memory.md)
- [`src/frontend/features/mobile/`](../features/mobile.md)
- [`src/frontend/features/mobile/canvas/`](../features/mobile/canvas.md)
- [`src/frontend/features/mobile/chat/`](../features/mobile/chat.md)
- [`src/frontend/features/mobile/factory/`](../features/mobile/factory.md)
- [`src/frontend/features/mobile/files/`](../features/mobile/files.md)
- [`src/frontend/features/mobile/new/`](../features/mobile/new.md)
- [`src/frontend/features/mobile/review/`](../features/mobile/review.md)
- [`src/frontend/features/mobile/sessions/`](../features/mobile/sessions.md)
- [`src/frontend/features/mobile/thread/`](../features/mobile/thread.md)
- [`src/frontend/features/mobile/workbench/`](../features/mobile/workbench.md)
- [`src/frontend/features/navigation/`](../features/navigation.md)
- [`src/frontend/features/notebook/`](../features/notebook.md)
- [`src/frontend/features/pi/`](../features/pi.md)
- [`src/frontend/features/pi/factory/`](../features/pi/factory.md)
- [`src/frontend/features/pi/findings/`](../features/pi/findings.md)
- [`src/frontend/features/pi/repo-map/`](../features/pi/repo-map.md)
- [`src/frontend/features/plugins/`](../features/plugins.md)
- [`src/frontend/features/projects/`](../features/projects.md)
- [`src/frontend/features/schedules/`](../features/schedules.md)
- [`src/frontend/features/settings/`](../features/settings.md)
- [`src/frontend/features/sharing/`](../features/sharing.md)
- [`src/frontend/features/sign-in/`](../features/sign-in.md)
- [`src/frontend/features/store/`](../features/store.md)
- [`src/frontend/features/threads/`](../features/threads.md)
- [`src/frontend/features/workbench/`](../features/workbench.md)
- [`src/frontend/features/zettelkasten/`](../features/zettelkasten.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ErrorText`](ui/ErrorText.tsx.md#interface-ErrorText) | function | ×112 | ×362 |  | `src/frontend/components/ui/ErrorText.tsx:5-8` |
| [`IconButton`](ui/IconButton.tsx.md#interface-IconButton) | function | ×39 | ×78 |  | `src/frontend/components/ui/IconButton.tsx:21-33` |
| [`LoadingPlaceholder`](ui/DocumentLoadState.tsx.md#interface-LoadingPlaceholder) | function | ×30 | ×39 | The performance record of a tab counts its content as missing while it holds `data-loading-placeholder` | `src/frontend/components/ui/DocumentLoadState.tsx:22-26` |
| [`StatusDot`](ui/StatusDot.tsx.md#interface-StatusDot) | function | ×23 | ×29 |  | `src/frontend/components/ui/StatusDot.tsx:37-71` |
| [`FloatingWindow`](ui/FloatingWindow.tsx.md#interface-FloatingWindow) | function | ×17 | ×38 | A modal window centered over the app; a click beside it and Escape call `onClose`. | `src/frontend/components/ui/FloatingWindow.tsx:161-163` |
| [`LoadFailure`](ui/DocumentLoadState.tsx.md#interface-LoadFailure) | function | ×15 | ×17 |  | `src/frontend/components/ui/DocumentLoadState.tsx:7-19` |
| [`LIBRARY_CLASS`](ui/Library.tsx.md#interface-LIBRARY_CLASS) | constant | ×11 | ×13 | The box around a library. Its parts take their layout from the width of this box. | `src/frontend/components/ui/Library.tsx:12` |
| [`StyledSelect`](ui/StyledSelect.tsx.md#interface-StyledSelect) | function | ×11 | ×14 | Dropdown select with keyboard control: on the closed select the up and down arrows open the list, Home and End pick at… | `src/frontend/components/ui/StyledSelect.tsx:24-74` |
| [`defineSnapView`](ui/snap-view/defineSnapView.ts.md#interface-defineSnapView) | function | ×11 | ×24 |  | `src/frontend/components/ui/snap-view/defineSnapView.ts:48-51` |
| [`Disclosure`](ui/Disclosure.tsx.md#interface-Disclosure) | function | ×10 | ×34 | A row that opens and closes the content below it. The content is mounted only while open, so closing loses its state. | `src/frontend/components/ui/Disclosure.tsx:63-90` |
| [`LibraryNote`](ui/Library.tsx.md#interface-LibraryNote) | function | ×10 | ×42 | A quiet line in place of cards. | `src/frontend/components/ui/Library.tsx:39-41` |
| [`PRIMARY_BUTTON_CLASS`](ui/controlClasses.ts.md#interface-PRIMARY_BUTTON_CLASS) | constant | ×10 | ×12 |  | `src/frontend/components/ui/controlClasses.ts:8` |
| [`StatusTone`](ui/StatusDot.tsx.md#interface-StatusTone) | type | ×10 | ×14 | `attention` waits on the user, `decision` on a choice of theirs, `landing` is finished work under review or merge. | `src/frontend/components/ui/StatusDot.tsx:6` |
| [`InTopBar`](ui/top-bar/TopBarSlots.tsx.md#interface-InTopBar) | function | ×9 | ×30 | Renders `children` into the `name` slot, or nothing while that slot is not mounted. | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:49-52` |
| [`ViewSwitch`](ui/ViewSwitch.tsx.md#interface-ViewSwitch) | function | ×9 | ×14 |  | `src/frontend/components/ui/ViewSwitch.tsx:11-36` |
| [`FileTreeItem`](ui/file-tree/FileTree.tsx.md#interface-FileTreeItem) | interface | ×8 | ×33 |  | `src/frontend/components/ui/file-tree/FileTree.tsx:50-106` |
| [`InlineConfirm`](ui/InlineConfirm.tsx.md#interface-InlineConfirm) | function | ×8 | ×10 |  | `src/frontend/components/ui/InlineConfirm.tsx:9-31` |
| [`SessionDot`](ui/SessionDot.tsx.md#interface-SessionDot) | function | ×8 | ×14 | Every dot takes the same room, so that titles line up. `className` may give it another size. | `src/frontend/components/ui/SessionDot.tsx:20-34` |
| [`showContent`](ui/snap-view/content.ts.md#interface-showContent) | function | ×8 | ×8 | Show `path` of `kind` beside the tab in front, in place of what an overview opened there before, or as a window without… | `src/frontend/components/ui/snap-view/content.ts:17-19` |
| [`LibraryScroll`](ui/Library.tsx.md#interface-LibraryScroll) | function | ×7 | ×18 | The scrolling part below the search or a page's head. | `src/frontend/components/ui/Library.tsx:34-36` |
| [`QUIET_BUTTON_CLASS`](ui/controlClasses.ts.md#interface-QUIET_BUTTON_CLASS) | constant | ×7 | ×12 |  | `src/frontend/components/ui/controlClasses.ts:10` |
| [`SidePanelScroll`](ui/SidePanel.tsx.md#interface-SidePanelScroll) | function | ×7 | ×14 | The vertical scroll area of a sidebar; its thumb shows while hovered or scrolling and takes no width. `className`… | `src/frontend/components/ui/SidePanel.tsx:273-352` |
| [`navigateView`](ui/snap-view/openViews.ts.md#interface-navigateView) | function | ×7 | ×8 | Point the view at something else of its kind; its content stays mounted. | `src/frontend/components/ui/snap-view/openViews.ts:246-250` |
| [`openViews`](ui/snap-view/openViews.ts.md#interface-openViews) | constant | ×7 | ×11 | In stacking order, the last one on top. | `src/frontend/components/ui/snap-view/openViews.ts:55` |
| [`useIsContentShown`](ui/snap-view/content.ts.md#interface-useIsContentShown) | function | ×7 | ×8 | Whether the view `id` can be seen: false beside a tab that is not in front or behind another tab of the side panel. | `src/frontend/components/ui/snap-view/content.ts:57-66` |
| [`usePillPopover`](ui/PillPopover.tsx.md#interface-usePillPopover) | function | ×7 | ×8 | Open state of a `PillPopover`: a press outside its trigger and panel or Escape closes it, closing puts focus inside the… | `src/frontend/components/ui/PillPopover.tsx:43-62` |
| [`ActionMenu`](ui/ActionMenu.tsx.md#interface-ActionMenu) | function | ×6 | ×12 | A trigger button and its menu of `ActionMenuItem`s, closed by an outside press or Escape. | `src/frontend/components/ui/ActionMenu.tsx:50-59` |
| [`ActionMenuItem`](ui/ActionMenu.tsx.md#interface-ActionMenuItem) | function | ×6 | ×18 | One row of an `ActionMenu`. Given `checked`, it is one choice of several. | `src/frontend/components/ui/ActionMenu.tsx:62-71` |
| [`CommandPicker`](ui/CommandPicker.tsx.md#interface-CommandPicker) | function | ×6 | ×6 | Picker behind a pill trigger: the list opens at the trigger, with a preview beside that. | `src/frontend/components/ui/CommandPicker.tsx:395-425` |
| [`ErrorBoundary`](ui/ErrorBoundary.tsx.md#interface-ErrorBoundary) | class | ×6 | ×14 |  | `src/frontend/components/ui/ErrorBoundary.tsx:15-45` |
| [`LibraryPageHead`](ui/Library.tsx.md#interface-LibraryPageHead) | function | ×6 | ×6 | The top row of a card's page: where the page belongs and its actions. | `src/frontend/components/ui/Library.tsx:116-123` |
| [`MenuPopover`](ui/MenuPopover.tsx.md#interface-MenuPopover) | function | ×6 | ×12 | A trigger and its popover menu, closed by an outside press or Escape, which puts the focus back on the trigger. | `src/frontend/components/ui/MenuPopover.tsx:104-149` |
| [`PillPopover`](ui/PillPopover.tsx.md#interface-PillPopover) | function | ×6 | ×14 | Pill trigger toggling an animated panel above or below it, `children` fill the panel. | `src/frontend/components/ui/PillPopover.tsx:83-170` |
| [`Switch`](ui/Switch.tsx.md#interface-Switch) | function | ×6 | ×6 |  | `src/frontend/components/ui/Switch.tsx:6-22` |
| [`ToolButton`](ui/ToolbarButtons.tsx.md#interface-ToolButton) | function | ×6 | ×14 | Icon-only button. `active` draws it as the selected tool, `toggle` also reports that to a screen reader. | `src/frontend/components/ui/ToolbarButtons.tsx:13-24` |
| [`useIsToolShown`](ui/snap-view/sidebarTools.ts.md#interface-useIsToolShown) | function | ×6 | ×6 | Whether the tool's view `id` can be seen: false in a collapsed sidebar or a tab that is not in front. | `src/frontend/components/ui/snap-view/sidebarTools.ts:96-101` |
| [`Collapse`](ui/Collapse.tsx.md#interface-Collapse) | function | ×5 | ×10 |  | `src/frontend/components/ui/Collapse.tsx:16-36` |
| [`ListRow`](ui/ListRow.tsx.md#interface-ListRow) | function | ×5 | ×6 |  | `src/frontend/components/ui/ListRow.tsx:46-72` |
| [`OpenView`](ui/snap-view/openViews.ts.md#interface-OpenView) | interface | ×5 | ×6 |  | `src/frontend/components/ui/snap-view/openViews.ts:20-38` |
| [`PanelToggleButton`](ui/PanelToggleButton.tsx.md#interface-PanelToggleButton) | function | ×5 | ×7 |  | `src/frontend/components/ui/PanelToggleButton.tsx:9-26` |
| [`PickerGroup`](ui/CommandPicker.tsx.md#interface-PickerGroup) | interface | ×5 | ×7 | Section of a picker list, headed by its `label`. | `src/frontend/components/ui/CommandPicker.tsx:30` |
| [`PillTabs`](ui/PillTabs.tsx.md#interface-PillTabs) | function | ×5 | ×5 | A row of rounded pill buttons choosing one of `options`; an option with `close` gets a close button after its pill.… | `src/frontend/components/ui/PillTabs.tsx:38-97` |
| [`SEPARATOR`](ui/ToolbarButtons.tsx.md#interface-SEPARATOR) | constant | ×5 | ×8 |  | `src/frontend/components/ui/ToolbarButtons.tsx:8` |
| [`SidePanel`](ui/SidePanel.tsx.md#interface-SidePanel) | function | ×5 | ×10 | A sidebar card at the `side` edge of the window, or a sheet at the bottom of its column. Scrolling content goes in a… | `src/frontend/components/ui/SidePanel.tsx:218-263` |
| [`TopBarSlotProvider`](ui/top-bar/TopBarSlots.tsx.md#interface-TopBarSlotProvider) | function | ×5 | ×10 | A scope of slots: what lies inside sees only the slots registered inside. | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:20-28` |
| [`closeView`](ui/snap-view/openViews.ts.md#interface-closeView) | function | ×5 | ×4 | Close the view wherever it shows; one that its tab renders is only put away. | `src/frontend/components/ui/snap-view/openViews.ts:258-262` |
| [`snapViewKind`](ui/snap-view/defineSnapView.ts.md#interface-snapViewKind) | function | ×5 | ×6 | The definition of an open view, undefined for one stored by a version that had another kind. | `src/frontend/components/ui/snap-view/defineSnapView.ts:74-76` |
| [`useShownContent`](ui/snap-view/content.ts.md#interface-useShownContent) | function | ×5 | ×5 | The `path` of `kind` last opened beside the tab in front or in a window, null without one. | `src/frontend/components/ui/snap-view/content.ts:29-32` |
| [`ConfirmDialog`](ui/Dialog.tsx.md#interface-ConfirmDialog) | function | ×4 | ×5 |  | `src/frontend/components/ui/Dialog.tsx:12-46` |
| [`Field`](ui/Field.tsx.md#interface-Field) | function | ×4 | ×14 |  | `src/frontend/components/ui/Field.tsx:11-19` |
| [`FileTree`](ui/file-tree/FileTree.tsx.md#interface-FileTree) | function | ×4 | ×7 | Shows `items` as a tree. A failed create, move or rename shows its reason in the tree. | `src/frontend/components/ui/file-tree/FileTree.tsx:482-511` |
| [`FloatingPicker`](ui/CommandPicker.tsx.md#interface-FloatingPicker) | function | ×4 | ×4 | Picker without a trigger, open while mounted: the list docks under the top bar's left end, or beside its preview. | `src/frontend/components/ui/CommandPicker.tsx:479-487` |
| [`ICON_BUTTON_CLASS`](ui/controlClasses.ts.md#interface-ICON_BUTTON_CLASS) | constant | ×4 | ×5 |  | `src/frontend/components/ui/controlClasses.ts:12` |
| [`LIBRARY_ICON_CLASS`](ui/Library.tsx.md#interface-LIBRARY_ICON_CLASS) | constant | ×4 | ×9 | Icon buttons on a card or a section's row. | `src/frontend/components/ui/Library.tsx:16` |
| [`LibrarySearch`](ui/Library.tsx.md#interface-LibrarySearch) | function | ×4 | ×4 |  | `src/frontend/components/ui/Library.tsx:23-31` |
| [`LibrarySection`](ui/Library.tsx.md#interface-LibrarySection) | function | ×4 | ×10 | Cards under a name that folds them away. | `src/frontend/components/ui/Library.tsx:44-60` |
| [`PopoverSelector`](ui/PopoverSelector.tsx.md#interface-PopoverSelector) | function | ×4 | ×4 | Pill trigger opening a list to pick one item from. The up and down arrows move through the items, Enter or Space picks,… | `src/frontend/components/ui/PopoverSelector.tsx:56-147` |
| [`TopBarSlot`](ui/top-bar/TopBarSlots.tsx.md#interface-TopBarSlot) | function | ×4 | ×50 | Registers the element `children` puts `ref` on as the `name` slot of the nearest provider. | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:31-35` |
| [`frontTab`](ui/snap-view/content.ts.md#interface-frontTab) | constant | ×4 | ×6 | Id of the tab in front, null before there is one; set by the app. | `src/frontend/components/ui/snap-view/content.ts:11` |
| [`isSidebarBeside`](ui/center.ts.md#interface-isSidebarBeside) | constant | ×4 | ×5 | The left sidebar lies open beside the center. A right panel dragged over the center then meets it, and both look like… | `src/frontend/components/ui/center.ts:39` |
| [`openSnapView`](ui/snap-view/defineSnapView.ts.md#interface-openSnapView) | function | ×4 | ×4 | Show the view as a window on top, wherever it was open before; `rect` places it. Returns its id. | `src/frontend/components/ui/snap-view/defineSnapView.ts:84-86` |
| [`useDetachDrag`](ui/snap-view/detachDrag.ts.md#interface-useDetachDrag) | function | ×4 | ×4 | The press handler of a handle that takes a view out of its place. Once it popped free, `onDetach` opens its window at… | `src/frontend/components/ui/snap-view/detachDrag.ts:83-125` |
| [`useReportPreview`](ui/CommandPicker.tsx.md#interface-useReportPreview) | function | ×4 | ×4 | Tell the picker around a preview that loads by itself that the preview shows its content. | `src/frontend/components/ui/CommandPicker.tsx:74-77` |
| [`useTopBarFit`](ui/top-bar/TopBarFit.tsx.md#interface-useTopBarFit) | function | ×4 | ×4 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:19-21` |
| [`BARRIER_TOP`](ui/top-bar/TopBarFit.tsx.md#interface-BARRIER_TOP) | constant | ×3 | ×3 | Where a page below the bar starts, as `top-*`, `pt-*` and in px. Literals, since Tailwind cannot read computed classes. | `src/frontend/components/ui/top-bar/TopBarFit.tsx:35` |
| [`COMPOSER_ICON_BUTTON`](ui/ComposerMicButton.tsx.md#interface-COMPOSER_ICON_BUTTON) | constant | ×3 | ×3 |  | `src/frontend/components/ui/ComposerMicButton.tsx:8` |
| [`EditorPage`](ui/EditorPage.tsx.md#interface-EditorPage) | function | ×3 | ×6 |  | `src/frontend/components/ui/EditorPage.tsx:12-34` |
| [`EditorProperty`](ui/EditorPage.tsx.md#interface-EditorProperty) | function | ×3 | ×26 |  | `src/frontend/components/ui/EditorPage.tsx:36-43` |
| [`ElevatedContainer`](ui/ElevatedContainer.tsx.md#interface-ElevatedContainer) | function | ×3 | ×10 |  | `src/frontend/components/ui/ElevatedContainer.tsx:22-43` |
| [`FIELD_CLASS`](ui/controlClasses.ts.md#interface-FIELD_CLASS) | constant | ×3 | ×7 |  | `src/frontend/components/ui/controlClasses.ts:3` |
| [`InlineText`](ui/InlineText.tsx.md#interface-InlineText) | function | ×3 | ×6 | Text edited in place: a click or Enter opens the editor, Enter or leaving saves, Esc cancels. | `src/frontend/components/ui/InlineText.tsx:30-139` |
| [`LibraryCard`](ui/Library.tsx.md#interface-LibraryCard) | function | ×3 | ×4 | An entry that opens something as a whole: title, summary and a quiet last line. | `src/frontend/components/ui/Library.tsx:73-113` |
| [`Placement`](ui/TreeGuides.tsx.md#interface-Placement) | interface | ×3 | ×6 | Where a row sits in the tree; `continues` tells per level above whether its guide runs on past the row. | `src/frontend/components/ui/TreeGuides.tsx:28` |
| [`ROOT_PLACEMENT`](ui/TreeGuides.tsx.md#interface-ROOT_PLACEMENT) | constant | ×3 | ×4 |  | `src/frontend/components/ui/TreeGuides.tsx:30` |
| [`SMALL_FIELD_CLASS`](ui/controlClasses.ts.md#interface-SMALL_FIELD_CLASS) | constant | ×3 | ×5 | For a field within a menu or popover. | `src/frontend/components/ui/controlClasses.ts:6` |
| [`SessionCard`](ui/SessionCard.tsx.md#interface-SessionCard) | function | ×3 | ×3 |  | `src/frontend/components/ui/SessionCard.tsx:22-38` |
| [`SessionState`](ui/SessionDot.tsx.md#interface-SessionState) | type | ×3 | ×3 | What a session asks of the user: `needsYou` to act, `done` to look, the others nothing. | `src/frontend/components/ui/SessionDot.tsx:7` |
| [`Skeleton`](ui/Skeleton.tsx.md#interface-Skeleton) | function | ×3 | ×3 |  | `src/frontend/components/ui/Skeleton.tsx:8-17` |
| [`SnapRect`](ui/snap-view/openViews.ts.md#interface-SnapRect) | interface | ×3 | ×3 |  | `src/frontend/components/ui/snap-view/openViews.ts:8` |
| [`Spinner`](ui/Spinner.tsx.md#interface-Spinner) | function | ×3 | ×5 |  | `src/frontend/components/ui/Spinner.tsx:6-12` |
| [`TREE_LABEL_TEXT`](ui/TreeGuides.tsx.md#interface-TREE_LABEL_TEXT) | constant | ×3 | ×4 | A row's label text; the caller adds its ink. | `src/frontend/components/ui/TreeGuides.tsx:24` |
| [`TREE_LINE_HEIGHT_PX`](ui/TreeGuides.tsx.md#interface-TREE_LINE_HEIGHT_PX) | constant | ×3 | ×3 | One line of a row. | `src/frontend/components/ui/TreeGuides.tsx:12` |
| [`TREE_ROW`](ui/TreeGuides.tsx.md#interface-TREE_ROW) | constant | ×3 | ×3 | A row's frame. | `src/frontend/components/ui/TreeGuides.tsx:22` |
| [`TreeChevron`](ui/TreeGuides.tsx.md#interface-TreeChevron) | function | ×3 | ×3 | A chevron that turns while its row is open. | `src/frontend/components/ui/TreeGuides.tsx:64-66` |
| [`TreeLead`](ui/TreeGuides.tsx.md#interface-TreeLead) | function | ×3 | ×3 | All a row shows left of its text: guides, its `mark` (a `TreeMark`) and a `chevron`, whose box also covers the mark. | `src/frontend/components/ui/TreeGuides.tsx:86-114` |
| [`TreeMark`](ui/TreeGuides.tsx.md#interface-TreeMark) | function | ×3 | ×6 | A row's mark, e.g. a status glyph, centred in the slot at `depth`; with `label` it is an image of that name. | `src/frontend/components/ui/TreeGuides.tsx:69-83` |
| [`UnfoldingTools`](ui/UnfoldingTools.tsx.md#interface-UnfoldingTools) | function | ×3 | ×6 | `opensTo` is the side the tools unfold to: left for a button at the right end of its bar. | `src/frontend/components/ui/UnfoldingTools.tsx:10-29` |
| [`childPlacement`](ui/TreeGuides.tsx.md#interface-childPlacement) | function | ×3 | ×5 |  | `src/frontend/components/ui/TreeGuides.tsx:32-35` |
| [`floatViewsOfTab`](ui/snap-view/openViews.ts.md#interface-floatViewsOfTab) | function | ×3 | ×3 | For a tab that goes without the user closing it: the views docked in it become windows, its own one goes with it. | `src/frontend/components/ui/snap-view/openViews.ts:276-279` |
| [`sidebarTakeover`](ui/SidebarTakeover.tsx.md#interface-sidebarTakeover) | constant | ×3 | ×5 |  | `src/frontend/components/ui/SidebarTakeover.tsx:24` |
| [`textStartPx`](ui/TreeGuides.tsx.md#interface-textStartPx) | constant | ×3 | ×4 | Where a row's text starts after `slots` mark-wide slots (its mark, a chevron). | `src/frontend/components/ui/TreeGuides.tsx:38` |
| [`toggleMode`](ui/snap-view/sidebarTools.ts.md#interface-toggleMode) | function | ×3 | ×4 | Enter the mode, or leave it when it is on screen, with `isOfRepo` only for the same `repo`. Without a `repo` it opens… | `src/frontend/components/ui/snap-view/sidebarTools.ts:245-251` |
| [`useFileTree`](ui/file-tree/useFileTree.ts.md#interface-useFileTree) | function | ×3 | ×3 | Open branches by id. With `storageKey` they are remembered on this device and shared by the trees with that key. | `src/frontend/components/ui/file-tree/useFileTree.ts:26-50` |
| [`useMenuPopover`](ui/MenuPopover.tsx.md#interface-useMenuPopover) | function | ×3 | ×3 | Open state of a trigger and its menu, closed by a press outside `ref` and, with `escape`, by Escape. | `src/frontend/components/ui/MenuPopover.tsx:30-38` |
| [`useProjectFilter`](ui/CommandPicker.tsx.md#interface-useProjectFilter) | function | ×3 | ×3 | Filter of a picker that Tab / Shift+Tab cycles through "All", `projects` and `extras`, views that are no project. | `src/frontend/components/ui/CommandPicker.tsx:434-457` |
| [`useTopBarSlot`](ui/top-bar/TopBarSlots.tsx.md#interface-useTopBarSlot) | function | ×3 | ×9 | The element registered as the `name` slot, null while none is mounted. | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:38-40` |
| [`ArchitectureIcon`](ui/ArchitectureIcon.tsx.md#interface-ArchitectureIcon) | function | ×2 | ×2 | Icon of layered planes, drawn like lucide icons. | `src/frontend/components/ui/ArchitectureIcon.tsx:2-14` |
| [`BoardColumn`](ui/BoardColumn.tsx.md#interface-BoardColumn) | function | ×2 | ×4 |  | `src/frontend/components/ui/BoardColumn.tsx:27-47` |
| [`Composer`](ui/Composer.tsx.md#interface-Composer) | function | ×2 | ×3 | The whole card. Enter submits while sending is possible, Shift+Enter breaks the line. | `src/frontend/components/ui/Composer.tsx:27-75` |
| [`ComposerEditorHandle`](ui/ComposerEditor.tsx.md#interface-ComposerEditorHandle) | interface | ×2 | ×2 |  | `src/frontend/components/ui/ComposerEditor.tsx:33-40` |
| [`ComposerMicButton`](ui/ComposerMicButton.tsx.md#interface-ComposerMicButton) | function | ×2 | ×2 | Starts and stops a dictation. The transcript streams in a panel above the nearest positioned ancestor and is appended… | `src/frontend/components/ui/ComposerMicButton.tsx:14-44` |
| [`ConnectionStatus`](ui/ConnectionStatus.tsx.md#interface-ConnectionStatus) | function | ×2 | ×2 |  | `src/frontend/components/ui/ConnectionStatus.tsx:15-24` |
| [`DataTable`](ui/DataTable.tsx.md#interface-DataTable) | function | ×2 | ×2 |  | `src/frontend/components/ui/DataTable.tsx:51-110` |
| [`EDITOR_PAGE`](ui/pages.ts.md#interface-EDITOR_PAGE) | constant | ×2 | ×3 | Neovim's page, like the PDF's (`.pdf-page`). | `src/frontend/components/ui/pages.ts:4` |
| [`EditorSection`](ui/EditorPage.tsx.md#interface-EditorSection) | function | ×2 | ×4 |  | `src/frontend/components/ui/EditorPage.tsx:45-52` |
| [`ElevationProvider`](ui/ElevatedContainer.tsx.md#interface-ElevationProvider) | function | ×2 | ×4 | Starts the nesting of the containers below at `base`. | `src/frontend/components/ui/ElevatedContainer.tsx:13-15` |
| [`LIBRARY_CARD_CLASS`](ui/Library.tsx.md#interface-LIBRARY_CARD_CLASS) | constant | ×2 | ×2 | The surface of a card, for content that is no `LibraryCard`. | `src/frontend/components/ui/Library.tsx:14` |
| [`LibraryCards`](ui/Library.tsx.md#interface-LibraryCards) | function | ×2 | ×6 | The cards of a section, each to be given in an `&lt;li>`: one below the other when narrow, in columns when wide. | `src/frontend/components/ui/Library.tsx:63-65` |
| [`Meter`](ui/Meter.tsx.md#interface-Meter) | function | ×2 | ×2 | Hairline bar filled to `percent`, at most to its end. | `src/frontend/components/ui/Meter.tsx:2-6` |
| [`PUT_AWAY`](ui/snap-view/openViews.ts.md#interface-PUT_AWAY) | constant | ×2 | ×2 | `dockedIn` of a view that shows nowhere but keeps e.g. unsaved text: a closed one that its tab renders, or one a tool… | `src/frontend/components/ui/snap-view/openViews.ts:43` |
| [`PreviewControls`](ui/CommandPicker.tsx.md#interface-PreviewControls) | function | ×2 | ×4 | The clickable part of a picker's preview: a press on it keeps the picker open and its search focused. | `src/frontend/components/ui/CommandPicker.tsx:194-197` |
| [`ROW_SWITCH_CLASSES`](ui/ViewSwitch.tsx.md#interface-ROW_SWITCH_CLASSES) | constant | ×2 | ×2 | The look of a switch in a sidebar's row: text alone, the chosen option brighter. | `src/frontend/components/ui/ViewSwitch.tsx:5-9` |
| [`SESSION_TEXT_WIDTH`](ui/SessionCard.tsx.md#interface-SESSION_TEXT_WIDTH) | constant | ×2 | ×2 |  | `src/frontend/components/ui/SessionCard.tsx:5` |
| [`SIDEBAR_CARD_CLASS`](ui/SidePanel.tsx.md#interface-SIDEBAR_CARD_CLASS) | constant | ×2 | ×2 | Look of a sidebar card, for every floating card that should read as one. | `src/frontend/components/ui/SidePanel.tsx:84` |
| [`SIDEBAR_DOCK`](ui/snap-view/openViews.ts.md#interface-SIDEBAR_DOCK) | constant | ×2 | ×2 | `dockedIn` of the view in the left sidebar. | `src/frontend/components/ui/snap-view/openViews.ts:41` |
| [`SIDE_CARD_INSET_PX`](ui/SidePanel.tsx.md#interface-SIDE_CARD_INSET_PX) | constant | ×2 | ×4 | Distances of an open card to the window's edges: `mt-3.5`, `mb-5` and the gutter. | `src/frontend/components/ui/SidePanel.tsx:15` |
| [`SMALL_ICON_BUTTON_CLASS`](ui/controlClasses.ts.md#interface-SMALL_ICON_BUTTON_CLASS) | constant | ×2 | ×2 | For an icon at the end of a menu row. | `src/frontend/components/ui/controlClasses.ts:15` |
| [`SnapSlot`](ui/snap-view/SnapContent.tsx.md#interface-SnapSlot) | function | ×2 | ×2 | Where the content of view `id` shows. Of several, the one `isFront` or else the one mounted last holds it; when that… | `src/frontend/components/ui/snap-view/SnapContent.tsx:51-68` |
| [`SnapViewKind`](ui/snap-view/defineSnapView.ts.md#interface-SnapViewKind) | interface | ×2 | ×2 |  | `src/frontend/components/ui/snap-view/defineSnapView.ts:8-30` |
| [`StaticRow`](ui/Disclosure.tsx.md#interface-StaticRow) | function | ×2 | ×3 | A row with nothing to open: a blank where a fold-out row has its chevron. | `src/frontend/components/ui/Disclosure.tsx:47-60` |
| [`TopBarExtra`](ui/top-bar/TopBarFit.tsx.md#interface-TopBarExtra) | function | ×2 | ×6 | Part of a control that collapses when the bar is short of room. | `src/frontend/components/ui/top-bar/TopBarFit.tsx:24-32` |
| [`TopBarPill`](ui/top-bar/TopBar.tsx.md#interface-TopBarPill) | function | ×2 | ×41 | A solid pill around selectors and readouts, hidden when empty. It keeps its size in a narrow bar unless it `canShrink`,… | `src/frontend/components/ui/top-bar/TopBar.tsx:207-211` |
| [`UndoRedoButtons`](ui/ToolbarButtons.tsx.md#interface-UndoRedoButtons) | function | ×2 | ×2 |  | `src/frontend/components/ui/ToolbarButtons.tsx:26-38` |
| [`centerNeeds`](ui/center.ts.md#interface-centerNeeds) | constant | ×2 | ×2 | What the chat in front needs: its top bar with the model name at its shortest. Measured by that bar, this until there… | `src/frontend/components/ui/center.ts:9` |
| [`enterMode`](ui/snap-view/sidebarTools.ts.md#interface-enterMode) | function | ×2 | ×2 | Open the tool in the sidebar as the mode of the tab in front, in place of the mode before. | `src/frontend/components/ui/snap-view/sidebarTools.ts:163-178` |
| [`isRemoveRowKey`](ui/CommandPicker.tsx.md#interface-isRemoveRowKey) | function | ×2 | ×2 | A bare Delete with the search caret at its end (before that it edits the search): the key that removes the highlighted… | `src/frontend/components/ui/CommandPicker.tsx:141-145` |
| [`isSidebarTool`](ui/snap-view/sidebarTools.ts.md#interface-isSidebarTool) | function | ×2 | ×2 |  | `src/frontend/components/ui/snap-view/sidebarTools.ts:87-89` |
| [`leaveMode`](ui/snap-view/sidebarTools.ts.md#interface-leaveMode) | function | ×2 | ×4 | Close the mode of the tab in front with all it opened, and put the sidebar back. Tells whether there was one. | `src/frontend/components/ui/snap-view/sidebarTools.ts:203-212` |
| [`neighbourKey`](ui/CommandPicker.tsx.md#interface-neighbourKey) | function | ×2 | ×2 | The row after `key`, for the last one the row before it: where the highlight goes once `key`'s row is removed. | `src/frontend/components/ui/CommandPicker.tsx:148-151` |
| [`offerLostText`](ui/ReplacedTexts.tsx.md#interface-offerLostText) | function | ×2 | ×3 | Tell the user why the file at `path` lacks their `text`. A blank `text` shows the message alone. | `src/frontend/components/ui/ReplacedTexts.tsx:26-28` |
| [`ownedViewId`](ui/snap-view/openViews.ts.md#interface-ownedViewId) | function | ×2 | ×2 | Id of the view of `kind` that tab `owner` renders itself, open or not. | `src/frontend/components/ui/snap-view/openViews.ts:141-143` |
| [`returnView`](ui/snap-view/openViews.ts.md#interface-returnView) | function | ×2 | ×3 | Give the view back to the tab that owns it, which shows it in full again. | `src/frontend/components/ui/snap-view/openViews.ts:265-267` |
| [`rightPanel`](ui/center.ts.md#interface-rightPanel) | constant | ×2 | ×3 | The side panel of the tab in front, null before there is one. | `src/frontend/components/ui/center.ts:30-36` |
| [`showInSidebar`](ui/snap-view/sidebarTools.ts.md#interface-showInSidebar) | function | ×2 | ×3 | `dockInSidebar`, with the sidebar open and nothing over it. | `src/frontend/components/ui/snap-view/sidebarTools.ts:143-147` |
| [`sidebarToolKinds`](ui/snap-view/defineSnapView.ts.md#interface-sidebarToolKinds) | function | ×2 | ×2 | The kinds with a `sidebarTool`, in the order of their buttons. | `src/frontend/components/ui/snap-view/defineSnapView.ts:79-81` |
| [`surfaceClass`](ui/PillPopover.tsx.md#interface-surfaceClass) | constant | ×2 | ×2 | Raised card look shared by the panel and anything shown beside it. | `src/frontend/components/ui/PillPopover.tsx:16` |
| [`useAltKeyPicker`](ui/CommandPicker.tsx.md#interface-useAltKeyPicker) | function | ×2 | ×2 | Open state of a `FloatingPicker` that Alt+`key` toggles in the active tab, except from a terminal. Another tab coming… | `src/frontend/components/ui/CommandPicker.tsx:463-476` |
| [`useHasTopBarSlot`](ui/top-bar/TopBarSlots.tsx.md#interface-useHasTopBarSlot) | function | ×2 | ×2 | Whether every one of `names` has a mounted slot. | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:43-46` |
| [`useInlineRename`](ui/file-tree/useInlineRename.ts.md#interface-useInlineRename) | function | ×2 | ×2 | Renames one row at a time: `renameOf` gives the row with a unique `key` its `rename`, `start` begins with the row of… | `src/frontend/components/ui/file-tree/useInlineRename.ts:17-27` |
| [`useOpenItem`](ui/snap-view/SnapContent.tsx.md#interface-useOpenItem) | function | ×2 | ×2 | Shows an item in the tabs, for the content of a view. | `src/frontend/components/ui/snap-view/SnapContent.tsx:130-132` |
| [`usePathTree`](ui/file-tree/useFileTree.ts.md#interface-usePathTree) | function | ×2 | ×2 | Open folders by path: all start collapsed, and collapsing one collapses what lies in it. With `storageKey` they are… | `src/frontend/components/ui/file-tree/useFileTree.ts:62-82` |
| [`useShownModeKind`](ui/snap-view/sidebarTools.ts.md#interface-useShownModeKind) | function | ×2 | ×2 | The mode in the sidebar, null without one. | `src/frontend/components/ui/snap-view/sidebarTools.ts:83-85` |
| [`useSidebarView`](ui/snap-view/SidebarView.tsx.md#interface-useSidebarView) | function | ×2 | ×2 | The view docked in the left sidebar, null without one. | `src/frontend/components/ui/snap-view/SidebarView.tsx:20-22` |
| [`BARLESS_CLASS`](ui/center.ts.md#interface-BARLESS_CLASS) | constant | ×1 | ×2 | Hides a bar of such a view. Touch keeps it: it has no key to close the view with. | `src/frontend/components/ui/center.ts:45` |
| [`BARRIER_PAD`](ui/top-bar/TopBarFit.tsx.md#interface-BARRIER_PAD) | constant | ×1 | ×2 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:36` |
| [`BARRIER_TOP_PX`](ui/top-bar/TopBarFit.tsx.md#interface-BARRIER_TOP_PX) | constant | ×1 | ×1 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:37` |
| [`CENTER_SURFACE_CLASS`](ui/CenterCard.tsx.md#interface-CENTER_SURFACE_CLASS) | constant | ×1 | ×1 | For the surface a card may cover, the card directly follows it. | `src/frontend/components/ui/CenterCard.tsx:11` |
| [`COMPOSER_CARD_CLASS`](ui/Composer.tsx.md#interface-COMPOSER_CARD_CLASS) | constant | ×1 | ×1 |  | `src/frontend/components/ui/Composer.tsx:16` |
| [`COMPOSER_ICON_BUTTON`](ui/ComposerMicButton.tsx.md#interface-COMPOSER_ICON_BUTTON) | re-export | ×1 | ×1 | from src/frontend/components/ui/ComposerMicButton.tsx | `src/frontend/components/ui/Composer.tsx:10` |
| [`COVERS_CENTER_CLASS`](ui/CenterCard.tsx.md#interface-COVERS_CENTER_CLASS) | constant | ×1 | ×1 | Hides the surface before it. | `src/frontend/components/ui/CenterCard.tsx:13` |
| [`CardMeta`](ui/ContainerCard.tsx.md#interface-CardMeta) | function | ×1 | ×1 | Renders nothing without a stage and a trailing text. | `src/frontend/components/ui/ContainerCard.tsx:10-23` |
| [`CenterCard`](ui/CenterCard.tsx.md#interface-CenterCard) | function | ×1 | ×2 | `children` over the surface before it, a sibling with `CENTER_SURFACE_CLASS`. Unmount it on `onShut`, not when it… | `src/frontend/components/ui/CenterCard.tsx:65-74` |
| [`ComposerEditor`](ui/ComposerEditor.tsx.md#interface-ComposerEditor) | constant | ×1 | ×1 | A markdown editor for a composer's draft that grows with its text. Changed props keep caret and undo history. | `src/frontend/components/ui/ComposerEditor.tsx:77-166` |
| [`ComposerSendButton`](ui/Composer.tsx.md#interface-ComposerSendButton) | function | ×1 | ×1 | Stop while streaming, a spinner while `busy`, else send, which a press reaches only when `ready`. `hasFollowUp` names… | `src/frontend/components/ui/Composer.tsx:78-98` |
| [`Container`](ui/ContainerCard.tsx.md#interface-Container) | function | ×1 | ×4 | A card whose title row opens and closes its content; the meta line always shows. | `src/frontend/components/ui/ContainerCard.tsx:26-50` |
| [`DEFAULT_DRAG_KIND`](ui/file-tree/FileTree.tsx.md#interface-DEFAULT_DRAG_KIND) | constant | ×1 | ×1 |  | `src/frontend/components/ui/file-tree/FileTree.tsx:125` |
| [`DataTableColumn`](ui/DataTable.tsx.md#interface-DataTableColumn) | interface | ×1 | ×2 | Plugins written by users pass these props and columns: add, never rename | `src/frontend/components/ui/DataTable.tsx:11-17` |
| [`EDITOR_INPUT_CLASS`](ui/EditorPage.tsx.md#interface-EDITOR_INPUT_CLASS) | constant | ×1 | ×4 |  | `src/frontend/components/ui/EditorPage.tsx:9` |
| [`EDITOR_TITLE_CLASS`](ui/EditorPage.tsx.md#interface-EDITOR_TITLE_CLASS) | constant | ×1 | ×1 |  | `src/frontend/components/ui/EditorPage.tsx:10` |
| [`FRAME_RADIUS_PX`](ui/snap-view/frame.ts.md#interface-FRAME_RADIUS_PX) | constant | ×1 | ×1 |  | `src/frontend/components/ui/snap-view/frame.ts:4` |
| [`FRAME_RESIZE_TICKS`](ui/snap-view/frame.ts.md#interface-FRAME_RESIZE_TICKS) | constant | ×1 | ×1 | SVG path of the resize ticks, in a 16 px box at the bottom right. | `src/frontend/components/ui/snap-view/frame.ts:3` |
| [`FileTreeCreateChoice`](ui/file-tree/FileTree.tsx.md#interface-FileTreeCreateChoice) | interface | ×1 | ×1 | A second input of a create form, e.g. the branch a new worktree starts from. | `src/frontend/components/ui/file-tree/FileTree.tsx:25-35` |
| [`FindBar`](ui/FindBar.tsx.md#interface-FindBar) | function | ×1 | ×1 | Mount once per page. Enter and Shift+Enter step through the hits, a press elsewhere or Ctrl/Cmd+arrow changes the area,… | `src/frontend/components/ui/FindBar.tsx:55-411` |
| [`Ledge`](ui/snap-view/Ledge.tsx.md#interface-Ledge) | function | ×1 | ×1 | Its host is positioned and as wide as the view. | `src/frontend/components/ui/snap-view/Ledge.tsx:26-71` |
| [`ListRowProps`](ui/ListRow.tsx.md#interface-ListRowProps) | interface | ×1 | ×1 |  | `src/frontend/components/ui/ListRow.tsx:18-41` |
| [`MARKDOWN_DRAFT`](ui/composerEditor/markdownDraft.ts.md#interface-MARKDOWN_DRAFT) | constant | ×1 | ×1 | Its keys run at `Prec.high`: a field's own keys need `Prec.highest` to come first. | `src/frontend/components/ui/composerEditor/markdownDraft.ts:33-43` |
| [`MIN_CONTENT_PX`](ui/center.ts.md#interface-MIN_CONTENT_PX) | constant | ×1 | ×1 | Narrowest document or canvas in the left sidebar. | `src/frontend/components/ui/center.ts:11` |
| [`MIN_PANEL_PX`](ui/center.ts.md#interface-MIN_PANEL_PX) | constant | ×1 | ×1 | Narrowest right panel beside the center. | `src/frontend/components/ui/center.ts:17` |
| [`ModeKeys`](ui/snap-view/ModeKeys.tsx.md#interface-ModeKeys) | function | ×1 | ×1 | `repoInFront` names the checkout of the project in front when no session tells it. | `src/frontend/components/ui/snap-view/ModeKeys.tsx:37-73` |
| [`NOTEBOOK_PAGE`](ui/pages.ts.md#interface-NOTEBOOK_PAGE) | constant | ×1 | ×1 | The notebook's page: Neovim's, its cells scroll inside it. | `src/frontend/components/ui/pages.ts:10` |
| [`NO_TOP_BAR_FIT`](ui/top-bar/TopBarFit.tsx.md#interface-NO_TOP_BAR_FIT) | constant | ×1 | ×1 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:14` |
| [`OVER_CENTER_CLASS`](ui/CenterCard.tsx.md#interface-OVER_CENTER_CLASS) | constant | ×1 | ×1 |  | `src/frontend/components/ui/CenterCard.tsx:14` |
| [`OpenItemProvider`](ui/snap-view/SnapContent.tsx.md#interface-OpenItemProvider) | constant | ×1 | ×2 | Lets `useOpenItem` work in the tabs and the app's sidebar. | `src/frontend/components/ui/snap-view/SnapContent.tsx:127` |
| [`OwnSnapContent`](ui/snap-view/SnapContent.tsx.md#interface-OwnSnapContent) | function | ×1 | ×2 | Content of the view `id` that the calling tab renders itself, so it keeps the tab's contexts and state wherever it… | `src/frontend/components/ui/snap-view/SnapContent.tsx:99-121` |
| [`PAGE_CLASS`](ui/top-bar/TopBarFit.tsx.md#interface-PAGE_CLASS) | constant | ×1 | ×1 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:40` |
| [`PAGE_GUTTER`](ui/top-bar/TopBarFit.tsx.md#interface-PAGE_GUTTER) | constant | ×1 | ×1 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:38` |
| [`PICKER_PANEL_RADIUS_PX`](ui/CommandPicker.tsx.md#interface-PICKER_PANEL_RADIUS_PX) | constant | ×1 | ×1 | Corner radius of the preview window. | `src/frontend/components/ui/CommandPicker.tsx:27` |
| [`PREVIEW_PAGE`](ui/pages.ts.md#interface-PREVIEW_PAGE) | constant | ×1 | ×1 | The rendered Markdown's page. | `src/frontend/components/ui/pages.ts:7` |
| [`PickerRowState`](ui/CommandPicker.tsx.md#interface-PickerRowState) | type | ×1 | ×1 | Whether a picker shows every row of its query. After a failed search it may still show rows found without it. | `src/frontend/components/ui/CommandPicker.tsx:33` |
| [`ReplacedTexts`](ui/ReplacedTexts.tsx.md#interface-ReplacedTexts) | function | ×1 | ×1 | All open messages, rendered once for the whole app. | `src/frontend/components/ui/ReplacedTexts.tsx:52-60` |
| [`ResizeEdges`](ui/columnResize.tsx.md#interface-ResizeEdges) | function | ×1 | ×1 | Drag strips on the side edges of the closest `relative` element, none without `onResizeStart`. | `src/frontend/components/ui/columnResize.tsx:46-56` |
| [`ResizeStart`](ui/columnResize.tsx.md#interface-ResizeStart) | type | ×1 | ×1 |  | `src/frontend/components/ui/columnResize.tsx:12` |
| [`RowAction`](ui/ListRow.tsx.md#interface-RowAction) | interface | ×1 | ×2 |  | `src/frontend/components/ui/ListRow.tsx:10-16` |
| [`SaveAsModal`](ui/SaveAsModal.tsx.md#interface-SaveAsModal) | function | ×1 | ×1 |  | `src/frontend/components/ui/SaveAsModal.tsx:22-53` |
| [`SelectionCard`](ui/SelectionCard.tsx.md#interface-SelectionCard) | function | ×1 | ×4 |  | `src/frontend/components/ui/SelectionCard.tsx:22-58` |
| [`SidebarTakeoverContent`](ui/SidebarTakeover.tsx.md#interface-SidebarTakeoverContent) | function | ×1 | ×2 | `children` filling the claimed sidebar under a bar with `title`, which leads back to the app's navigation. | `src/frontend/components/ui/SidebarTakeover.tsx:125-145` |
| [`SidebarTakeoverSlot`](ui/SidebarTakeover.tsx.md#interface-SidebarTakeoverSlot) | function | ×1 | ×1 |  | `src/frontend/components/ui/SidebarTakeover.tsx:115-122` |
| [`SidebarView`](ui/snap-view/SidebarView.tsx.md#interface-SidebarView) | function | ×1 | ×1 | `view` filling the left sidebar: one with a ledge has just that, any other that is no tool a bar with a button for… | `src/frontend/components/ui/snap-view/SidebarView.tsx:25-54` |
| [`SnapContentLayer`](ui/snap-view/SnapContent.tsx.md#interface-SnapContentLayer) | function | ×1 | ×1 | The content of every open view, and of a closed stage until it slid away. Render it once, inside the providers the… | `src/frontend/components/ui/snap-view/SnapContent.tsx:135-146` |
| [`SnapParams`](ui/snap-view/openViews.ts.md#interface-SnapParams) | interface | ×1 | ×3 | What a view shows; one kind shows the same `path` of the same project only once. | `src/frontend/components/ui/snap-view/openViews.ts:11-18` |
| [`SnapWindows`](ui/snap-view/SnapWindows.tsx.md#interface-SnapWindows) | function | ×1 | ×1 | Every floating view. `activeTabId` is the tab whose side panel takes a dropped one, `onDocked` hears of a view docked… | `src/frontend/components/ui/snap-view/SnapWindows.tsx:201-242` |
| [`Stage`](ui/snap-view/Stage.tsx.md#interface-Stage) | function | ×1 | ×2 | `children` with the enclosing tab's stage over them. The box around needs a position. | `src/frontend/components/ui/snap-view/Stage.tsx:32-48` |
| [`SubmitKey`](ui/ComposerEditor.tsx.md#interface-SubmitKey) | type | ×1 | ×2 | The key that submitted the draft. | `src/frontend/components/ui/ComposerEditor.tsx:43` |
| [`TREE_META_TEXT`](ui/TreeGuides.tsx.md#interface-TREE_META_TEXT) | constant | ×1 | ×1 |  | `src/frontend/components/ui/TreeGuides.tsx:25` |
| [`TabView`](ui/snap-view/TabView.tsx.md#interface-TabView) | function | ×1 | ×1 |  | `src/frontend/components/ui/snap-view/TabView.tsx:33-38` |
| [`TopBar`](ui/top-bar/TopBar.tsx.md#interface-TopBar) | function | ×1 | ×1 | A toolbar floating over the workspace, whose content scrolls on underneath. Every control lies in a `TopBarPill` or a… | `src/frontend/components/ui/top-bar/TopBar.tsx:178-204` |
| [`TopBarFit`](ui/top-bar/TopBarFit.tsx.md#interface-TopBarFit) | interface | ×1 | ×1 | What of a bar would cover the chat column under it. | `src/frontend/components/ui/top-bar/TopBarFit.tsx:12` |
| [`TopBarFitContext`](ui/top-bar/TopBarFit.tsx.md#interface-TopBarFitContext) | constant | ×1 | ×2 | The surrounding bar's fit; null outside a bar, where controls stay expanded. | `src/frontend/components/ui/top-bar/TopBarFit.tsx:17` |
| [`TopBarTransparent`](ui/top-bar/TopBar.tsx.md#interface-TopBarTransparent) | function | ×1 | ×14 | Holds icon buttons without a backing, hidden when empty. With `fitIgnore` an adaptive bar does not count its room, for… | `src/frontend/components/ui/top-bar/TopBar.tsx:214-216` |
| [`TreeActionButton`](ui/file-tree/FileTree.tsx.md#interface-TreeActionButton) | function | ×1 | ×4 | A row's small icon button. | `src/frontend/components/ui/file-tree/FileTree.tsx:146-157` |
| [`TreeMetaColumn`](ui/TreeGuides.tsx.md#interface-TreeMetaColumn) | interface | ×1 | ×1 | A right-aligned meta column, `chars` characters wide. | `src/frontend/components/ui/TreeGuides.tsx:117` |
| [`TreeMetaHeaders`](ui/TreeGuides.tsx.md#interface-TreeMetaHeaders) | function | ×1 | ×1 | The headers of the meta columns, lined up with the values below. | `src/frontend/components/ui/TreeGuides.tsx:145-147` |
| [`TreeMetaValues`](ui/TreeGuides.tsx.md#interface-TreeMetaValues) | function | ×1 | ×1 | A row's meta values, each in its column. | `src/frontend/components/ui/TreeGuides.tsx:140-142` |
| [`WindowHeader`](ui/FloatingWindow.tsx.md#interface-WindowHeader) | function | ×1 | ×1 | The header of a floating window, for content that decides itself what it shows. Outside a window it has no close button. | `src/frontend/components/ui/FloatingWindow.tsx:68-70` |
| [`WorktreesIcon`](ui/WorktreesIcon.tsx.md#interface-WorktreesIcon) | function | ×1 | ×1 | Icon of one node branching into three, drawn like lucide icons. | `src/frontend/components/ui/WorktreesIcon.tsx:2-16` |
| [`centerCardClass`](ui/CenterCard.tsx.md#interface-centerCardClass) | function | ×1 | ×1 | Place of a card that is or was over the center, and what it does to the surface beneath. | `src/frontend/components/ui/CenterCard.tsx:17-21` |
| [`centerGrowth`](ui/center.ts.md#interface-centerGrowth) | constant | ×1 | ×1 | How much wider the center gets until the left sidebar reaches the place it eases to: negative while that opens, 0 at… | `src/frontend/components/ui/center.ts:42` |
| [`closePagesOverCompanion`](ui/snap-view/sidebarTools.ts.md#interface-closePagesOverCompanion) | function | ×1 | ×1 | Close what was opened from the mode over its companion. Tells whether there was anything. | `src/frontend/components/ui/snap-view/sidebarTools.ts:190-200` |
| [`closeSavedView`](ui/snap-view/defineSnapView.ts.md#interface-closeSavedView) | function | ×1 | ×1 | Close the view once its kind saved it, then call `onClosed`. It stays when the save is refused or it shows something… | `src/frontend/components/ui/snap-view/defineSnapView.ts:54-64` |
| [`closeViewsOfTab`](ui/snap-view/openViews.ts.md#interface-closeViewsOfTab) | function | ×1 | ×1 | For a tab the user closes: closes the views docked in it and its own one. | `src/frontend/components/ui/snap-view/openViews.ts:282-285` |
| [`continueListOrBreakLine`](ui/composerEditor/markdownEditing.ts.md#interface-continueListOrBreakLine) | function | ×1 | ×1 | Starts the next item in a list, else a new line. | `src/frontend/components/ui/composerEditor/markdownEditing.ts:40-42` |
| [`dockView`](ui/snap-view/openViews.ts.md#interface-dockView) | function | ×1 | ×1 | Show the open view in front in the side panel of tab `dock`, or in the left sidebar (`SIDEBAR_DOCK`), whose view before… | `src/frontend/components/ui/snap-view/openViews.ts:168-174` |
| [`findView`](ui/snap-view/openViews.ts.md#interface-findView) | function | ×1 | ×1 | The open view of `kind` that shows `params`. | `src/frontend/components/ui/snap-view/openViews.ts:111-113` |
| [`floatOwnView`](ui/snap-view/openViews.ts.md#interface-floatOwnView) | function | ×1 | ×1 | Show the view that tab `owner` renders itself as a window on top. Returns its id. | `src/frontend/components/ui/snap-view/openViews.ts:146-152` |
| [`floatView`](ui/snap-view/openViews.ts.md#interface-floatView) | function | ×1 | ×2 | Show the open view as a window on top, at `rect` or its last place. Returns its id. | `src/frontend/components/ui/snap-view/openViews.ts:162-165` |
| [`isCoveredInSidebar`](ui/snap-view/openViews.ts.md#interface-isCoveredInSidebar) | function | ×1 | ×1 | Whether a tool took the view's place in the left sidebar. | `src/frontend/components/ui/snap-view/openViews.ts:58-60` |
| [`isInWindow`](ui/snap-view/ModeKeys.tsx.md#interface-isInWindow) | function | ×1 | ×1 | Whether `target` lies in a floating window, whose Escape is its own. | `src/frontend/components/ui/snap-view/ModeKeys.tsx:17-21` |
| [`isModeOpen`](ui/snap-view/sidebarTools.ts.md#interface-isModeOpen) | constant | ×1 | ×1 |  | `src/frontend/components/ui/snap-view/sidebarTools.ts:187` |
| [`lastModeRepo`](ui/snap-view/sidebarTools.ts.md#interface-lastModeRepo) | constant | ×1 | ×1 | The checkout a mode was last opened for, null before the first. | `src/frontend/components/ui/snap-view/sidebarTools.ts:75` |
| [`leftCover`](ui/center.ts.md#interface-leftCover) | constant | ×1 | ×2 | The left sidebar while it holds content, else null. | `src/frontend/components/ui/center.ts:27` |
| [`linesReplacedBy`](ui/ReplacedTexts.tsx.md#interface-linesReplacedBy) | function | ×1 | ×1 | The lines of `mine` from the first to the last one that differs from `theirs`. | `src/frontend/components/ui/ReplacedTexts.tsx:31-39` |
| [`mathRanges`](ui/composerEditor/liveMath.ts.md#interface-mathRanges) | function | ×1 | ×1 | The formulas outside of code, in document order. | `src/frontend/components/ui/composerEditor/liveMath.ts:54-62` |
| [`modeRepo`](ui/snap-view/sidebarTools.ts.md#interface-modeRepo) | constant | ×1 | ×2 | `useModeRepo` outside of rendering. | `src/frontend/components/ui/snap-view/sidebarTools.ts:72` |
| [`offerReplacedText`](ui/ReplacedTexts.tsx.md#interface-offerReplacedText) | function | ×1 | ×2 | Show what of `mine` the text `theirs` replaced in the file at `path`. False when that is no text, e.g. for removed… | `src/frontend/components/ui/ReplacedTexts.tsx:42-47` |
| [`openSidebarTool`](ui/snap-view/sidebarTools.ts.md#interface-openSidebarTool) | function | ×1 | ×1 | Show the tool at `path` as the mode of the tab in front. | `src/frontend/components/ui/snap-view/sidebarTools.ts:259-262` |
| [`openView`](ui/snap-view/openViews.ts.md#interface-openView) | function | ×1 | ×1 | Show a view of `kind` as a window on top, wherever it was open before; `rect` places it. An open one takes over the… | `src/frontend/components/ui/snap-view/openViews.ts:128-138` |
| [`relocateViewProject`](ui/snap-view/openViews.ts.md#interface-relocateViewProject) | function | ×1 | ×1 | Point the views of project `oldSlug` at `newSlug`, also where the slug is part of the path. | `src/frontend/components/ui/snap-view/openViews.ts:288-294` |
| [`returnClosedView`](ui/snap-view/openViews.ts.md#interface-returnClosedView) | function | ×1 | ×2 | Give tab `owner` its own view back when that was closed; one still in a window or panel stays there. | `src/frontend/components/ui/snap-view/openViews.ts:270-273` |
| [`returnToDefaultView`](ui/snap-view/sidebarTools.ts.md#interface-returnToDefaultView) | function | ×1 | ×1 | After the last thing over the tab's chat closed: put the side panel away, its tabs stay. With a view left in the… | `src/frontend/components/ui/snap-view/sidebarTools.ts:239-242` |
| [`roundedPageClip`](ui/top-bar/TopBarFit.tsx.md#interface-roundedPageClip) | function | ×1 | ×1 | `clip-path` that cuts a box to a centered `width` (CSS length) with rounded corners. | `src/frontend/components/ui/top-bar/TopBarFit.tsx:43-46` |
| [`showStage`](ui/snap-view/content.ts.md#interface-showStage) | function | ×1 | ×3 | Show `path` of `kind` in the middle of the tab in front, over its chat, or as a window without a tab. | `src/frontend/components/ui/snap-view/content.ts:22-26` |
| [`sidebarContentWidth`](ui/center.ts.md#interface-sidebarContentWidth) | function | ×1 | ×1 | Width of content in the left sidebar: `share` of both, within what fits beside the center. | `src/frontend/components/ui/center.ts:13-15` |
| [`stepOutOfMode`](ui/snap-view/sidebarTools.ts.md#interface-stepOutOfMode) | function | ×1 | ×1 | Close the innermost thing over the tab's chat: pages beside a stage, what covers the chat, the pages of its mode, then… | `src/frontend/components/ui/snap-view/sidebarTools.ts:234-236` |
| [`stepOutOfTab`](ui/snap-view/content.ts.md#interface-stepOutOfTab) | constant | ×1 | ×2 | One step out of what the tab in front shows, null when it shows its chat alone. Escape takes it once no mode is open. | `src/frontend/components/ui/snap-view/content.ts:14` |
| [`toolButton`](ui/ToolbarButtons.tsx.md#interface-toolButton) | constant | ×1 | ×1 |  | `src/frontend/components/ui/ToolbarButtons.tsx:10` |
| [`uncoverCenter`](ui/center.ts.md#interface-uncoverCenter) | function | ×1 | ×1 | Bring the center back into view, with `isCenteredKept` not from under a centered tab. Tells whether it was covered. | `src/frontend/components/ui/center.ts:48-54` |
| [`uncoverTab`](ui/snap-view/sidebarTools.ts.md#interface-uncoverTab) | constant | ×1 | ×1 | Close what covers the whole tab in front. Tells whether there was anything. | `src/frontend/components/ui/snap-view/sidebarTools.ts:231` |
| [`useCenterCardWidth`](ui/CenterCard.tsx.md#interface-useCenterCardWidth) | function | ×1 | ×1 | Width of a `card` over the center, its parent. `onArrived` belongs to its `SidePanel`: from then on the card goes along… | `src/frontend/components/ui/CenterCard.tsx:32-62` |
| [`useColumnWidth`](ui/columnResize.tsx.md#interface-useColumnWidth) | function | ×1 | ×1 | The width shared by every `[data-chat-column]` box, at most that of its parent. `startResize` goes on an edge's… | `src/frontend/components/ui/columnResize.tsx:18-43` |
| [`useFrontContent`](ui/snap-view/content.ts.md#interface-useFrontContent) | function | ×1 | ×1 | The view of one of `kinds` that came to the front last, one on screen before a covered one; null without any. | `src/frontend/components/ui/snap-view/content.ts:38-45` |
| [`useLaidOver`](ui/CenterCard.tsx.md#interface-useLaidOver) | function | ×1 | ×1 | Whether a card lies over the center: until it slid off, so that the surface beneath is not laid out anew on the way.… | `src/frontend/components/ui/CenterCard.tsx:24-29` |
| [`useModeRepo`](ui/snap-view/sidebarTools.ts.md#interface-useModeRepo) | function | ×1 | ×1 | The checkout the tool `kind` in the sidebar was opened for, null when it follows the session in front. | `src/frontend/components/ui/snap-view/sidebarTools.ts:78-80` |
| [`useOffersSidebar`](ui/SidebarTakeover.tsx.md#interface-useOffersSidebar) | function | ×1 | ×1 | Makes the sidebar claimable while the calling component, which draws it, is mounted. | `src/frontend/components/ui/SidebarTakeover.tsx:49-54` |
| [`useReportCovered`](ui/snap-view/content.ts.md#interface-useReportCovered) | function | ×1 | ×1 | Reports from a side panel whether something covers the view `id` docked in it. | `src/frontend/components/ui/snap-view/content.ts:48-54` |
| [`useSidebarTakeover`](ui/SidebarTakeover.tsx.md#interface-useSidebarTakeover) | function | ×1 | ×1 | Claims the sidebar while `view` is on screen and `isInFront`; null where the app has none. With `onClose` (keep it… | `src/frontend/components/ui/SidebarTakeover.tsx:73-100` |
| [`viewTabItem`](ui/snap-view/defineSnapView.ts.md#interface-viewTabItem) | function | ×1 | ×1 | What a tab shows for the view, null for one only its own tab renders. | `src/frontend/components/ui/snap-view/defineSnapView.ts:67-71` |
| [`watchOpenViews`](ui/snap-view/openViews.ts.md#interface-watchOpenViews) | function | ×1 | ×1 | Bring back the views open before a reload and follow renamed and deleted files until the returned function runs. | `src/frontend/components/ui/snap-view/openViews.ts:312-326` |

**`ErrorText`** · `src/frontend/components/ui/ErrorText.tsx:5-8` · function · ×112 files · ×362 uses

```tsx
export function ErrorText({ children, className }: { children?: ReactNode; className?: string })
```

**`IconButton`** · `src/frontend/components/ui/IconButton.tsx:21-33` · function · ×39 files · ×78 uses

```tsx
export function IconButton({ icon: Icon, label, onClick, onPointerDown, disabled, danger, isPressed, className }: IconButtonProps)
```

**`LoadingPlaceholder`** · `src/frontend/components/ui/DocumentLoadState.tsx:22-26` · function · ×30 files · ×39 uses

```tsx
export function LoadingPlaceholder({ size = "panel" }: { size?: LoadStateSize })
```

The performance record of a tab counts its content as missing while it holds `data-loading-placeholder`

**`StatusDot`** · `src/frontend/components/ui/StatusDot.tsx:37-71` · function · ×23 files · ×29 uses

```tsx
export function StatusDot({ tone, share = 0, label, icon: Icon, className }: {
  tone: StatusTone
  /** Progress from 0 to 1, drawn as an arc around the dot. With one, `icon` has no effect. */
  share?: number
  /** A sign inside the dot, where colour alone must not tell the state. It needs a larger size in `className`. */
  icon?: LucideIcon
  className?: string
  /** Says the state to a screen reader and as the dot's tooltip, where no text beside the dot does. */
  label?: string
})
```

**`FloatingWindow`** · `src/frontend/components/ui/FloatingWindow.tsx:161-163` · function · ×17 files · ×38 uses

```tsx
export function FloatingWindow(props: FloatingWindowProps)
```

A modal window centered over the app; a click beside it and Escape call `onClose`.

- Hides with its tab and keeps its state
- Takes the focus on open unless a child already has it
- A `dialog` or `form` lies above the other windows and pads its content
- Gives the text fields inside a background, unless they have one

**`LoadFailure`** · `src/frontend/components/ui/DocumentLoadState.tsx:7-19` · function · ×15 files · ×17 uses

```tsx
export function LoadFailure({ message, onRetry, size = "panel" }: { message: ReactNode; onRetry: () => void; size?: LoadStateSize })
```

**`LIBRARY_CLASS`** · `src/frontend/components/ui/Library.tsx:12` · constant · ×11 files · ×13 uses

```tsx
export const LIBRARY_CLASS
```

The box around a library. Its parts take their layout from the width of this box.

**`StyledSelect`** · `src/frontend/components/ui/StyledSelect.tsx:24-74` · function · ×11 files · ×14 uses

```tsx
export function StyledSelect({ options, value, onChange, ariaLabel = "Select option", variant = "box", className, disabled = false, quiet = false }: StyledSelectProps)
```

Dropdown select with keyboard control: on the closed select the up and down arrows open the list, Home and End pick at once.

**`defineSnapView`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:48-51` · function · ×11 files · ×24 uses

```ts
export function defineSnapView(definition: SnapViewKind): SnapViewKind
```

**`Disclosure`** · `src/frontend/components/ui/Disclosure.tsx:63-90` · function · ×10 files · ×34 uses

```tsx
export function Disclosure({ summary, icon, actions, defaultOpen = false, open: openByOwner, onOpenChange, summaryClassName, between, children, className, contentClassName }: DisclosureProps)
```

A row that opens and closes the content below it. The content is mounted only while open, so closing loses its state.

**`LibraryNote`** · `src/frontend/components/ui/Library.tsx:39-41` · function · ×10 files · ×42 uses

```tsx
export function LibraryNote({ children }: { children: ReactNode })
```

A quiet line in place of cards.

**`PRIMARY_BUTTON_CLASS`** · `src/frontend/components/ui/controlClasses.ts:8` · constant · ×10 files · ×12 uses

```ts
export const PRIMARY_BUTTON_CLASS
```

**`StatusTone`** · `src/frontend/components/ui/StatusDot.tsx:6` · type · ×10 files · ×14 uses

```tsx
export type StatusTone
```

`attention` waits on the user, `decision` on a choice of theirs, `landing` is finished work under review or merge.

**`InTopBar`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:49-52` · function · ×9 files · ×30 uses

```tsx
export function InTopBar({ name, children }: { name: TopBarSlotName; children: ReactNode })
```

Renders `children` into the `name` slot, or nothing while that slot is not mounted.

**`ViewSwitch`** · `src/frontend/components/ui/ViewSwitch.tsx:11-36` · function · ×9 files · ×14 uses

```tsx
export function ViewSwitch<T extends string | boolean>({ label = "Show as", value, onChange, options, className = "flex gap-px rounded-md bg-surface p-0.5", buttonClass = "rounded px-2 py-0.5 text-xs transition-colors", activeClass = "bg-surface-elevated text-ink", inactiveClass = "text-ink-subtle hover:text-ink" }: {
  label?: string
  value: T
  onChange: (value: T) => void
  options: readonly (readonly [T, string])[]
  className?: string
  buttonClass?: string
  activeClass?: string
  inactiveClass?: string
})
```

**`FileTreeItem`** · `src/frontend/components/ui/file-tree/FileTree.tsx:50-106` · interface · ×8 files · ×33 uses

```tsx
export interface FileTreeItem<T = unknown>
```

**`InlineConfirm`** · `src/frontend/components/ui/InlineConfirm.tsx:9-31` · function · ×8 files · ×10 uses

```tsx
export function InlineConfirm({ question, busy, onYes, onNo }: {
  question: string
  busy?: boolean
  onYes: () => void
  onNo: () => void
})
```

**`SessionDot`** · `src/frontend/components/ui/SessionDot.tsx:20-34` · function · ×8 files · ×14 uses

```tsx
export function SessionDot({ state, label, share = 0, className }: {
  state: SessionState
  /** What exactly goes on, for a screen reader and the tooltip; absent where text beside the dot says it. */
  label?: string
  /** Progress of a merge from 0 to 1, drawn as an arc around the dot. */
  share?: number
  className?: string
})
```

Every dot takes the same room, so that titles line up. `className` may give it another size.

**`showContent`** · `src/frontend/components/ui/snap-view/content.ts:17-19` · function · ×8 files · ×8 uses

```ts
export function showContent({ kind }: SnapViewKind, params: Pick<SnapParams, "path" | "title">): string
```

Show `path` of `kind` beside the tab in front, in place of what an overview opened there before, or as a window without a tab. Returns the view's id.

**`LibraryScroll`** · `src/frontend/components/ui/Library.tsx:34-36` · function · ×7 files · ×18 uses

```tsx
export function LibraryScroll({ children }: { children: ReactNode })
```

The scrolling part below the search or a page's head.

**`QUIET_BUTTON_CLASS`** · `src/frontend/components/ui/controlClasses.ts:10` · constant · ×7 files · ×12 uses

```ts
export const QUIET_BUTTON_CLASS
```

**`SidePanelScroll`** · `src/frontend/components/ui/SidePanel.tsx:273-352` · function · ×7 files · ×14 uses

```tsx
export function SidePanelScroll({ className, hasTopLine = true, scrollerRef: outerScrollerRef, children }: {
  className?: string
  /** Off where nothing lies above the content in the card. */
  hasTopLine?: boolean
  scrollerRef?: Ref<HTMLDivElement>
  children: ReactNode
})
```

The vertical scroll area of a sidebar; its thumb shows while hovered or scrolling and takes no width. `className` styles the scrolling element.

**`navigateView`** · `src/frontend/components/ui/snap-view/openViews.ts:246-250` · function · ×7 files · ×8 uses

```ts
export function navigateView(id: string, params: Partial<SnapParams>)
```

Point the view at something else of its kind; its content stays mounted.

**`openViews`** · `src/frontend/components/ui/snap-view/openViews.ts:55` · constant · ×7 files · ×11 uses

```ts
export const openViews
```

In stacking order, the last one on top.

**`useIsContentShown`** · `src/frontend/components/ui/snap-view/content.ts:57-66` · function · ×7 files · ×8 uses

```ts
export function useIsContentShown(id: string): boolean
```

Whether the view `id` can be seen: false beside a tab that is not in front or behind another tab of the side panel.

**`usePillPopover`** · `src/frontend/components/ui/PillPopover.tsx:43-62` · function · ×7 files · ×8 uses

```tsx
export function usePillPopover(onClose: () => void = closeNothing): PillPopoverState
```

Open state of a `PillPopover`: a press outside its trigger and panel or Escape closes it, closing puts focus inside the panel back on the trigger, then runs `onClose`.

**`ActionMenu`** · `src/frontend/components/ui/ActionMenu.tsx:50-59` · function · ×6 files · ×12 uses

```tsx
export function ActionMenu({ trigger, children, ...panel }: PanelProps & {
  trigger: (open: boolean, toggle: () => void) => ReactNode
  children: (close: () => void) => ReactNode
})
```

A trigger button and its menu of `ActionMenuItem`s, closed by an outside press or Escape.

**`ActionMenuItem`** · `src/frontend/components/ui/ActionMenu.tsx:62-71` · function · ×6 files · ×18 uses

```tsx
export function ActionMenuItem({ checked, className, children, ...props }: Omit<ButtonHTMLAttributes<HTMLButtonElement>, "type"> & { checked?: boolean })
```

One row of an `ActionMenu`. Given `checked`, it is one choice of several.

**`CommandPicker`** · `src/frontend/components/ui/CommandPicker.tsx:395-425` · function · ×6 files · ×6 uses

```tsx
export function CommandPicker<T>({ triggerLabel, triggerContent, triggerClassName, disabled, placement = "above", panelClassName, popover: controlledPopover, ...list }: PickerListProps<T> & {
  triggerLabel: string
  triggerContent: ReactNode
  triggerClassName?: string
  disabled?: boolean
  placement?: "above" | "below"
  panelClassName?: string
  /** Set when the caller opens the picker itself, e.g. from a shortcut. */
  popover?: PillPopoverState
})
```

Picker behind a pill trigger: the list opens at the trigger, with a preview beside that.

**`ErrorBoundary`** · `src/frontend/components/ui/ErrorBoundary.tsx:15-45` · class · ×6 files · ×14 uses

```tsx
export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState>
```

**`LibraryPageHead`** · `src/frontend/components/ui/Library.tsx:116-123` · function · ×6 files · ×6 uses

```tsx
export function LibraryPageHead({ place, actions }: { place?: ReactNode; actions?: ReactNode })
```

The top row of a card's page: where the page belongs and its actions.

**`MenuPopover`** · `src/frontend/components/ui/MenuPopover.tsx:104-149` · function · ×6 files · ×12 uses

```tsx
export function MenuPopover({ trigger, children, className }: {
  trigger: (open: boolean, toggle: () => void) => ReactNode
  children: (open: boolean, close: () => void) => ReactNode
  className?: string
})
```

A trigger and its popover menu, closed by an outside press or Escape, which puts the focus back on the trigger.

- `children` renders the menu as one element placed `absolute` next to the trigger; it still gets `true` while the closed menu fades out
- A downward menu without room below in its scroll container or the viewport opens upward instead

**`PillPopover`** · `src/frontend/components/ui/PillPopover.tsx:83-170` · function · ×6 files · ×14 uses

```tsx
export function PillPopover({
  popover, triggerLabel, triggerContent, triggerClassName, disabled, label, placement = "above", align = "start", panelClassName, onKeyDown, portal, anchor: anchorSelector, children,
}: PanelPlacement & {
  popover: PillPopoverState
  /** Accessible name of the trigger, `label` that of the panel. */
  triggerLabel: string
  triggerContent: ReactNode
  triggerClassName?: string
  disabled?: boolean
  label: string
  placement?: "above" | "below"
  panelClassName?: string
  /** Keys pressed on the trigger or inside the panel. */
  onKeyDown?: (event: KeyboardEvent<HTMLDivElement>) => void
  children: ReactNode
})
```

Pill trigger toggling an animated panel above or below it, `children` fill the panel.

**`Switch`** · `src/frontend/components/ui/Switch.tsx:6-22` · function · ×6 files · ×6 uses

```tsx
export function Switch({ label, checked, onToggle, disabled = false }: { label: string; checked: boolean; onToggle: () => void; disabled?: boolean })
```

**`ToolButton`** · `src/frontend/components/ui/ToolbarButtons.tsx:13-24` · function · ×6 files · ×14 uses

```tsx
export function ToolButton({ icon: Icon, label, active = false, toggle = false, ...props }: {
  icon: LucideIcon
  label: string
  active?: boolean
  toggle?: boolean
} & Omit<ButtonHTMLAttributes<HTMLButtonElement>, "aria-label" | "aria-pressed" | "className" | "children">)
```

Icon-only button. `active` draws it as the selected tool, `toggle` also reports that to a screen reader.

**`useIsToolShown`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:96-101` · function · ×6 files · ×6 uses

```ts
export function useIsToolShown(id: string): boolean
```

Whether the tool's view `id` can be seen: false in a collapsed sidebar or a tab that is not in front.

**`Collapse`** · `src/frontend/components/ui/Collapse.tsx:16-36` · function · ×5 files · ×10 uses

```tsx
export function Collapse({ open, children, ...props }: CollapseProps)
```

**`ListRow`** · `src/frontend/components/ui/ListRow.tsx:46-72` · function · ×5 files · ×6 uses

```tsx
export function ListRow({ title, mark, meta, end, note, actions = [], label, isShown = false, isMuted = false, wraps = false, isUnread = false, onOpen, className }: ListRowProps)
```

**`OpenView`** · `src/frontend/components/ui/snap-view/openViews.ts:20-38` · interface · ×5 files · ×6 uses

```ts
export interface OpenView extends SnapParams
```

**`PanelToggleButton`** · `src/frontend/components/ui/PanelToggleButton.tsx:9-26` · function · ×5 files · ×7 uses

```tsx
export function PanelToggleButton({ open, onClick, openLabel, closeLabel, side = "right" }: {
  open: boolean
  onClick: () => void
  openLabel: string
  closeLabel: string
  side?: "left" | "right"
})
```

**`PickerGroup`** · `src/frontend/components/ui/CommandPicker.tsx:30` · interface · ×5 files · ×7 uses

```tsx
export interface PickerGroup<T>
```

Section of a picker list, headed by its `label`.

**`PillTabs`** · `src/frontend/components/ui/PillTabs.tsx:38-97` · function · ×5 files · ×5 uses

```tsx
export function PillTabs<T extends string>({ options, value, onChange, tabs, className, pillClassName }: {
  /** `ariaLabel` names an icon-only option; `onPointerDown` starts a drag of the pill, a plain click still selects it. */
  options: readonly { value: T; label: ReactNode; ariaLabel?: string; close?: { label: string; onClick: () => void }; onPointerDown?: (event: PointerEvent<HTMLElement>) => void }[]
  value: T
  onChange: (value: T) => void
  tabs?: TabSemantics
  className?: string
  pillClassName?: string
})
```

A row of rounded pill buttons choosing one of `options`; an option with `close` gets a close button after its pill.
With `tabs` the row is a `tablist` controlling one panel, with the keyboard of the WAI-ARIA tabs pattern: arrows, Home and End select.

**`SEPARATOR`** · `src/frontend/components/ui/ToolbarButtons.tsx:8` · constant · ×5 files · ×8 uses

```tsx
export const SEPARATOR
```

**`SidePanel`** · `src/frontend/components/ui/SidePanel.tsx:218-263` · function · ×5 files · ×10 uses

```tsx
export function SidePanel({ open, onShut, onArrived, label, className, children, ref, ...placement }: SidePanelProps)
```

A sidebar card at the `side` edge of the window, or a sheet at the bottom of its column. Scrolling content goes in a `SidePanelScroll`.

The content stays mounted while the panel is closed, then inert, and when `side` changes.

**`TopBarSlotProvider`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:20-28` · function · ×5 files · ×10 uses

```tsx
export function TopBarSlotProvider({ children }: { children: ReactNode })
```

A scope of slots: what lies inside sees only the slots registered inside.

**`closeView`** · `src/frontend/components/ui/snap-view/openViews.ts:258-262` · function · ×5 files · ×4 uses

```ts
export function closeView(id: string)
```

Close the view wherever it shows; one that its tab renders is only put away.

**`snapViewKind`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:74-76` · function · ×5 files · ×6 uses

```ts
export function snapViewKind(kind: string): SnapViewKind | undefined
```

The definition of an open view, undefined for one stored by a version that had another kind.

**`useShownContent`** · `src/frontend/components/ui/snap-view/content.ts:29-32` · function · ×5 files · ×5 uses

```ts
export function useShownContent({ kind }: Pick<SnapViewKind, "kind">): string | null
```

The `path` of `kind` last opened beside the tab in front or in a window, null without one.

**`ConfirmDialog`** · `src/frontend/components/ui/Dialog.tsx:12-46` · function · ×4 files · ×5 uses

```tsx
export function ConfirmDialog({ open, icon, title, body, confirmLabel, topLayer, onConfirm, onCancel }: {
  open: boolean
  icon: LucideIcon
  title: string
  body: string
  confirmLabel: string
  /** Lies above every z-index, for a question asked from a view that covers the app. */
  topLayer?: boolean
  onConfirm: () => void
  onCancel: () => void
})
```

**`Field`** · `src/frontend/components/ui/Field.tsx:11-19` · function · ×4 files · ×14 uses

```tsx
export function Field({ label, children, compact = false }: { label: string; children: ReactNode; compact?: boolean })
```

**`FileTree`** · `src/frontend/components/ui/file-tree/FileTree.tsx:482-511` · function · ×4 files · ×7 uses

```tsx
export function FileTree<T>({ items, controller, label, loading, create, headerActions, renderBeforeItem, onMoveToRoot, hidesLabel }: FileTreeProps<T>)
```

Shows `items` as a tree. A failed create, move or rename shows its reason in the tree.

**`FloatingPicker`** · `src/frontend/components/ui/CommandPicker.tsx:479-487` · function · ×4 files · ×4 uses

```tsx
export function FloatingPicker<T>({ onClose, panelClassName, ...list }: PickerListProps<T> & { onClose: () => void; panelClassName?: string })
```

Picker without a trigger, open while mounted: the list docks under the top bar's left end, or beside its preview.

**`ICON_BUTTON_CLASS`** · `src/frontend/components/ui/controlClasses.ts:12` · constant · ×4 files · ×5 uses

```ts
export const ICON_BUTTON_CLASS
```

**`LIBRARY_ICON_CLASS`** · `src/frontend/components/ui/Library.tsx:16` · constant · ×4 files · ×9 uses

```tsx
export const LIBRARY_ICON_CLASS
```

Icon buttons on a card or a section's row.

**`LibrarySearch`** · `src/frontend/components/ui/Library.tsx:23-31` · function · ×4 files · ×4 uses

```tsx
export function LibrarySearch({ label, query, onQuery, actions }: { label: string; query: string; onQuery: (query: string) => void; actions?: ReactNode })
```

**`LibrarySection`** · `src/frontend/components/ui/Library.tsx:44-60` · function · ×4 files · ×10 uses

```tsx
export function LibrarySection({ name, count, actions, defaultOpen = true, onOpenChange, children }: {
  name: string
  count: number
  actions?: ReactNode
  defaultOpen?: boolean
  onOpenChange?: (isOpen: boolean) => void
  children: ReactNode
})
```

Cards under a name that folds them away.

**`PopoverSelector`** · `src/frontend/components/ui/PopoverSelector.tsx:56-147` · function · ×4 files · ×4 uses

```tsx
export function PopoverSelector<T>({
  triggerLabel, triggerContent, triggerClassName, label, categories, itemKey, isSelected, renderItem, onSelect,
  onReorderCategories, footer, switcher, headerAction, view, emptyText = "Nothing to select", placement = "above", panelClassName, onClose,
}: PopoverSelectorProps<T>)
```

Pill trigger opening a list to pick one item from. The up and down arrows move through the items, Enter or Space picks, Escape closes.

**`TopBarSlot`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:31-35` · function · ×4 files · ×50 uses

```tsx
export function TopBarSlot({ name, children }: { name: TopBarSlotName; children: (ref: RefCallback<HTMLElement>) => ReactNode })
```

Registers the element `children` puts `ref` on as the `name` slot of the nearest provider.

**`frontTab`** · `src/frontend/components/ui/snap-view/content.ts:11` · constant · ×4 files · ×6 uses

```ts
export const frontTab
```

Id of the tab in front, null before there is one; set by the app.

**`isSidebarBeside`** · `src/frontend/components/ui/center.ts:39` · constant · ×4 files · ×5 uses

```ts
export const isSidebarBeside
```

The left sidebar lies open beside the center. A right panel dragged over the center then meets it, and both look like one card.

**`openSnapView`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:84-86` · function · ×4 files · ×4 uses

```ts
export function openSnapView({ kind }: SnapViewKind, params: SnapParams, rect?: SnapRect): string
```

Show the view as a window on top, wherever it was open before; `rect` places it. Returns its id.

**`useDetachDrag`** · `src/frontend/components/ui/snap-view/detachDrag.ts:83-125` · function · ×4 files · ×4 uses

```ts
export function useDetachDrag({ subject, id }: { subject: string; id?: string }, onDetach: (rect: SnapRect) => string | null | Promise<string | null>): (event: ReactPointerEvent<HTMLElement>) => void
```

The press handler of a handle that takes a view out of its place. Once it popped free, `onDetach` opens its window at the given place and answers the view's id, null when nothing opened.

- `id` is the open view's, undefined for one that is not open yet
- `subject` names what the handle takes out: another one, or unmounting, ends the drag before that

**`useReportPreview`** · `src/frontend/components/ui/CommandPicker.tsx:74-77` · function · ×4 files · ×4 uses

```tsx
export function useReportPreview(hasContent: boolean): void
```

Tell the picker around a preview that loads by itself that the preview shows its content.

**`useTopBarFit`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:19-21` · function · ×4 files · ×4 uses

```tsx
export function useTopBarFit(): TopBarFit | null
```

**`BARRIER_TOP`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:35` · constant · ×3 files · ×3 uses

```tsx
export const BARRIER_TOP
```

Where a page below the bar starts, as `top-*`, `pt-*` and in px. Literals, since Tailwind cannot read computed classes.

**`COMPOSER_ICON_BUTTON`** · `src/frontend/components/ui/ComposerMicButton.tsx:8` · constant · ×3 files · ×3 uses

```tsx
export const COMPOSER_ICON_BUTTON
```

**`EditorPage`** · `src/frontend/components/ui/EditorPage.tsx:12-34` · function · ×3 files · ×6 uses

```tsx
export function EditorPage({ actions, title, properties, children, notice }: {
  actions?: ReactNode
  /** The title's text or field; absent while the entry loads. */
  title?: ReactNode
  /** `EditorProperty` lines. */
  properties?: ReactNode
  children: ReactNode
  /** Stays in sight at the bottom, e.g. why a change was refused. */
  notice?: ReactNode
})
```

**`EditorProperty`** · `src/frontend/components/ui/EditorPage.tsx:36-43` · function · ×3 files · ×26 uses

```tsx
export function EditorProperty({ label, children }: { label: string; children: ReactNode })
```

**`ElevatedContainer`** · `src/frontend/components/ui/ElevatedContainer.tsx:22-43` · function · ×3 files · ×10 uses

```tsx
export function ElevatedContainer({ hoverLift = false, className, children, ref, ...props }: ElevatedContainerProps)
```

**`FIELD_CLASS`** · `src/frontend/components/ui/controlClasses.ts:3` · constant · ×3 files · ×7 uses

```ts
export const FIELD_CLASS
```

**`InlineText`** · `src/frontend/components/ui/InlineText.tsx:30-139` · function · ×3 files · ×6 uses

```tsx
export function InlineText({ value, label, multiline, renderValue, startEditing, onOpen, withReason, onSave, onDone, className }: InlineTextProps)
```

Text edited in place: a click or Enter opens the editor, Enter or leaving saves, Esc cancels.

**`LibraryCard`** · `src/frontend/components/ui/Library.tsx:73-113` · function · ×3 files · ×4 uses

```tsx
export function LibraryCard({ title, summary, label, control, footer, footerEnd, actions, isMuted = false, isShown, onOpen }: {
  title: string
  summary?: ReactNode
  /** Accessible name, by default the title with the summary. */
  label?: string
  control?: ReactNode
  footer?: ReactNode
  /** At the right of `footer`; gives way to `actions` while they show. */
  footerEnd?: ReactNode
  actions?: ReactNode
  isMuted?: boolean
  /** Whether what it opens is on screen beside the library. Left out for a card on its own, which is drawn with a box. */
  isShown?: boolean
  onOpen: () => void
})
```

An entry that opens something as a whole: title, summary and a quiet last line.

- `control` always shows at the top right
- `actions` show on hover or focus

**`Placement`** · `src/frontend/components/ui/TreeGuides.tsx:28` · interface · ×3 files · ×6 uses

```tsx
export interface Placement
```

Where a row sits in the tree; `continues` tells per level above whether its guide runs on past the row.

**`ROOT_PLACEMENT`** · `src/frontend/components/ui/TreeGuides.tsx:30` · constant · ×3 files · ×4 uses

```tsx
export const ROOT_PLACEMENT: Placement
```

**`SMALL_FIELD_CLASS`** · `src/frontend/components/ui/controlClasses.ts:6` · constant · ×3 files · ×5 uses

```ts
export const SMALL_FIELD_CLASS
```

For a field within a menu or popover.

**`SessionCard`** · `src/frontend/components/ui/SessionCard.tsx:22-38` · function · ×3 files · ×3 uses

```tsx
export function SessionCard({ title, mark, isUnread = false, place, at, now, snippet }: SessionCardProps)
```

**`SessionState`** · `src/frontend/components/ui/SessionDot.tsx:7` · type · ×3 files · ×3 uses

```tsx
export type SessionState
```

What a session asks of the user: `needsYou` to act, `done` to look, the others nothing.

**`Skeleton`** · `src/frontend/components/ui/Skeleton.tsx:8-17` · function · ×3 files · ×3 uses

```tsx
export function Skeleton({ className }: SkeletonProps)
```

**`SnapRect`** · `src/frontend/components/ui/snap-view/openViews.ts:8` · interface · ×3 files · ×3 uses

```ts
export interface SnapRect
```

**`Spinner`** · `src/frontend/components/ui/Spinner.tsx:6-12` · function · ×3 files · ×5 uses

```tsx
export function Spinner({ label }: { label: string })
```

**`TREE_LABEL_TEXT`** · `src/frontend/components/ui/TreeGuides.tsx:24` · constant · ×3 files · ×4 uses

```tsx
export const TREE_LABEL_TEXT
```

A row's label text; the caller adds its ink.

**`TREE_LINE_HEIGHT_PX`** · `src/frontend/components/ui/TreeGuides.tsx:12` · constant · ×3 files · ×3 uses

```tsx
export const TREE_LINE_HEIGHT_PX
```

One line of a row.

**`TREE_ROW`** · `src/frontend/components/ui/TreeGuides.tsx:22` · constant · ×3 files · ×3 uses

```tsx
export const TREE_ROW
```

A row's frame.

**`TreeChevron`** · `src/frontend/components/ui/TreeGuides.tsx:64-66` · function · ×3 files · ×3 uses

```tsx
export function TreeChevron({ isOpen }: { isOpen: boolean })
```

A chevron that turns while its row is open.

**`TreeLead`** · `src/frontend/components/ui/TreeGuides.tsx:86-114` · function · ×3 files · ×3 uses

```tsx
export function TreeLead({ placement, mark, hasChildrenShown = false, chevron, lineHeight = TREE_LINE_HEIGHT_PX }: {
  placement: Placement
  mark?: ReactNode
  hasChildrenShown?: boolean
  chevron?: ReactNode
  lineHeight?: number
})
```

All a row shows left of its text: guides, its `mark` (a `TreeMark`) and a `chevron`, whose box also covers the mark.

**`TreeMark`** · `src/frontend/components/ui/TreeGuides.tsx:69-83` · function · ×3 files · ×6 uses

```tsx
export function TreeMark({ depth, lineHeight = TREE_LINE_HEIGHT_PX, label, className, children }: {
  depth: number
  lineHeight?: number
  label?: string
  className?: string
  children: ReactNode
})
```

A row's mark, e.g. a status glyph, centred in the slot at `depth`; with `label` it is an image of that name.

**`UnfoldingTools`** · `src/frontend/components/ui/UnfoldingTools.tsx:10-29` · function · ×3 files · ×6 uses

```tsx
export function UnfoldingTools({ icon: Icon, label, isOpen, onToggle, opensTo = "right", children }: {
  icon: LucideIcon
  label: string
  isOpen: boolean
  onToggle: () => void
  opensTo?: "left" | "right"
  children: ReactNode
})
```

`opensTo` is the side the tools unfold to: left for a button at the right end of its bar.

**`childPlacement`** · `src/frontend/components/ui/TreeGuides.tsx:32-35` · function · ×3 files · ×5 uses

```tsx
export function childPlacement(parent: Placement, isLast: boolean): Placement
```

**`floatViewsOfTab`** · `src/frontend/components/ui/snap-view/openViews.ts:276-279` · function · ×3 files · ×3 uses

```ts
export function floatViewsOfTab(tabId: string)
```

For a tab that goes without the user closing it: the views docked in it become windows, its own one goes with it.

**`sidebarTakeover`** · `src/frontend/components/ui/SidebarTakeover.tsx:24` · constant · ×3 files · ×5 uses

```tsx
export const sidebarTakeover
```

**`textStartPx`** · `src/frontend/components/ui/TreeGuides.tsx:38` · constant · ×3 files · ×4 uses

```tsx
export const textStartPx
```

Where a row's text starts after `slots` mark-wide slots (its mark, a chevron).

**`toggleMode`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:245-251` · function · ×3 files · ×4 uses

```ts
export function toggleMode(tool: SnapViewKind, { repo = null, isOfRepo = false }: { repo?: string | null; isOfRepo?: boolean } = {})
```

Enter the mode, or leave it when it is on screen, with `isOfRepo` only for the same `repo`. Without a `repo` it opens only when it has something for the session in front.

**`useFileTree`** · `src/frontend/components/ui/file-tree/useFileTree.ts:26-50` · function · ×3 files · ×3 uses

```ts
export function useFileTree({ storageKey, defaultExpanded = [] }: { storageKey?: string; defaultExpanded?: readonly string[] } = {}): FileBranchController
```

Open branches by id. With `storageKey` they are remembered on this device and shared by the trees with that key.

**`useMenuPopover`** · `src/frontend/components/ui/MenuPopover.tsx:30-38` · function · ×3 files · ×3 uses

```tsx
export function useMenuPopover({ escape = true }: { escape?: boolean } = {}): MenuPopoverState
```

Open state of a trigger and its menu, closed by a press outside `ref` and, with `escape`, by Escape.

**`useProjectFilter`** · `src/frontend/components/ui/CommandPicker.tsx:434-457` · function · ×3 files · ×3 uses

```tsx
export function useProjectFilter(projects: readonly string[], extras: readonly string[] = [])
```

Filter of a picker that Tab / Shift+Tab cycles through "All", `projects` and `extras`, views that are no project.

- `active`: the chosen project or extra, null for All
- `bar`: for the picker's `header`, null while there is nothing to choose
- `onKeyDown`: call it first in the picker's `onKeyDown`, true when it took the key

**`useTopBarSlot`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:38-40` · function · ×3 files · ×9 uses

```tsx
export function useTopBarSlot(name: TopBarSlotName): HTMLElement | null
```

The element registered as the `name` slot, null while none is mounted.

**`ArchitectureIcon`** · `src/frontend/components/ui/ArchitectureIcon.tsx:2-14` · function · ×2 files · ×2 uses

```tsx
export function ArchitectureIcon({ className }: { className?: string })
```

Icon of layered planes, drawn like lucide icons.

**`BoardColumn`** · `src/frontend/components/ui/BoardColumn.tsx:27-47` · function · ×2 files · ×4 uses

```tsx
export function BoardColumn({ title, titleAs: Title = "span", count, countExtra, marker, action, bodyProps, children, footer, className, ...frameProps }: BoardColumnProps)
```

**`Composer`** · `src/frontend/components/ui/Composer.tsx:27-75` · function · ×2 files · ×3 uses

```tsx
export function Composer({
  value, onValueChange, onSubmit, onStop, label, placeholder, disabled = false, isStreaming = false, busy = false,
  canSend = value.trim().length > 0, onPaste, leading, children,
}: {
  value: string
  onValueChange: (value: string) => void
  onSubmit: () => void
  onStop?: () => void
  label?: string
  placeholder?: string
  disabled?: boolean
  isStreaming?: boolean
  /** Shows a spinner instead of send, e.g. while an attachment is extracted. */
  busy?: boolean
  canSend?: boolean
  /** Runs before the editor's own paste, preventing it takes the paste over. */
  onPaste?: (event: ClipboardEvent<HTMLElement>) => void
  /** Controls at the left of the action row. */
  leading?: ReactNode
  /** Overlays above the draft, e.g. a completion menu. */
  children?: ReactNode
})
```

The whole card. Enter submits while sending is possible, Shift+Enter breaks the line.

**`ComposerEditorHandle`** · `src/frontend/components/ui/ComposerEditor.tsx:33-40` · interface · ×2 files · ×2 uses

```tsx
export interface ComposerEditorHandle
```

**`ComposerMicButton`** · `src/frontend/components/ui/ComposerMicButton.tsx:14-44` · function · ×2 files · ×2 uses

```tsx
export function ComposerMicButton({ value, onValueChange, disabled }: { value: string | (() => string); onValueChange: (value: string) => void; disabled?: boolean })
```

Starts and stops a dictation. The transcript streams in a panel above the nearest positioned ancestor and is appended
to `value` (or what it answers then) on stop. `disabled` blocks starting only: a running recording can always be stopped.

**`ConnectionStatus`** · `src/frontend/components/ui/ConnectionStatus.tsx:15-24` · function · ×2 files · ×2 uses

```tsx
export function ConnectionStatus({ className }: { className?: string })
```

**`DataTable`** · `src/frontend/components/ui/DataTable.tsx:51-110` · function · ×2 files · ×2 uses

```tsx
export function DataTable<R extends Row>({ rows, columns, sort: initialSort, filter = false, onRowClick }: DataTableProps<R>)
```

**`EDITOR_PAGE`** · `src/frontend/components/ui/pages.ts:4` · constant · ×2 files · ×3 uses

```ts
export const EDITOR_PAGE
```

Neovim's page, like the PDF's (`.pdf-page`).

**`EditorSection`** · `src/frontend/components/ui/EditorPage.tsx:45-52` · function · ×2 files · ×4 uses

```tsx
export function EditorSection({ name, actions, children }: { name: string; actions?: ReactNode; children: ReactNode })
```

**`ElevationProvider`** · `src/frontend/components/ui/ElevatedContainer.tsx:13-15` · function · ×2 files · ×4 uses

```tsx
export function ElevationProvider({ base = 0, children }: { base?: number; children: React.ReactNode })
```

Starts the nesting of the containers below at `base`.

**`LIBRARY_CARD_CLASS`** · `src/frontend/components/ui/Library.tsx:14` · constant · ×2 files · ×2 uses

```tsx
export const LIBRARY_CARD_CLASS
```

The surface of a card, for content that is no `LibraryCard`.

**`LibraryCards`** · `src/frontend/components/ui/Library.tsx:63-65` · function · ×2 files · ×6 uses

```tsx
export function LibraryCards({ label, children }: { label?: string; children: ReactNode })
```

The cards of a section, each to be given in an `<li>`: one below the other when narrow, in columns when wide.

**`Meter`** · `src/frontend/components/ui/Meter.tsx:2-6` · function · ×2 files · ×2 uses

```tsx
export function Meter({ percent }: { percent: number })
```

Hairline bar filled to `percent`, at most to its end.

**`PUT_AWAY`** · `src/frontend/components/ui/snap-view/openViews.ts:43` · constant · ×2 files · ×2 uses

```ts
export const PUT_AWAY
```

`dockedIn` of a view that shows nowhere but keeps e.g. unsaved text: a closed one that its tab renders, or one a tool covers in the left sidebar.

**`PreviewControls`** · `src/frontend/components/ui/CommandPicker.tsx:194-197` · function · ×2 files · ×4 uses

```tsx
export function PreviewControls({ children }: { children: ReactNode })
```

The clickable part of a picker's preview: a press on it keeps the picker open and its search focused.

**`ROW_SWITCH_CLASSES`** · `src/frontend/components/ui/ViewSwitch.tsx:5-9` · constant · ×2 files · ×2 uses

```tsx
export const ROW_SWITCH_CLASSES
```

The look of a switch in a sidebar's row: text alone, the chosen option brighter.

**`SESSION_TEXT_WIDTH`** · `src/frontend/components/ui/SessionCard.tsx:5` · constant · ×2 files · ×2 uses

```tsx
export const SESSION_TEXT_WIDTH
```

**`SIDEBAR_CARD_CLASS`** · `src/frontend/components/ui/SidePanel.tsx:84` · constant · ×2 files · ×2 uses

```tsx
export const SIDEBAR_CARD_CLASS
```

Look of a sidebar card, for every floating card that should read as one.

**`SIDEBAR_DOCK`** · `src/frontend/components/ui/snap-view/openViews.ts:41` · constant · ×2 files · ×2 uses

```ts
export const SIDEBAR_DOCK
```

`dockedIn` of the view in the left sidebar.

**`SIDE_CARD_INSET_PX`** · `src/frontend/components/ui/SidePanel.tsx:15` · constant · ×2 files · ×4 uses

```tsx
export const SIDE_CARD_INSET_PX
```

Distances of an open card to the window's edges: `mt-3.5`, `mb-5` and the gutter.

**`SMALL_ICON_BUTTON_CLASS`** · `src/frontend/components/ui/controlClasses.ts:15` · constant · ×2 files · ×2 uses

```ts
export const SMALL_ICON_BUTTON_CLASS
```

For an icon at the end of a menu row.

**`SnapSlot`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:51-68` · function · ×2 files · ×2 uses

```tsx
export function SnapSlot({ id, isFront = false, className }: { id: string; isFront?: boolean; className?: string })
```

Where the content of view `id` shows. Of several, the one `isFront` or else the one mounted last holds it; when that one goes, the next takes over.

**`SnapViewKind`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:8-30` · interface · ×2 files · ×2 uses

```ts
export interface SnapViewKind
```

**`StaticRow`** · `src/frontend/components/ui/Disclosure.tsx:47-60` · function · ×2 files · ×3 uses

```tsx
export function StaticRow({ summary, icon, actions, summaryClassName, between, className }: StaticRowProps)
```

A row with nothing to open: a blank where a fold-out row has its chevron.

**`TopBarExtra`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:24-32` · function · ×2 files · ×6 uses

```tsx
export function TopBarExtra({ collapsed, children }: { collapsed: boolean; children: ReactNode })
```

Part of a control that collapses when the bar is short of room.

**`TopBarPill`** · `src/frontend/components/ui/top-bar/TopBar.tsx:207-211` · function · ×2 files · ×41 uses

```tsx
export function TopBarPill({ children, ref, canShrink = false }: { children?: ReactNode; ref?: Ref<HTMLDivElement>; canShrink?: boolean })
```

A solid pill around selectors and readouts, hidden when empty. It keeps its size in a narrow bar unless it `canShrink`, which one per bar may.

**`UndoRedoButtons`** · `src/frontend/components/ui/ToolbarButtons.tsx:26-38` · function · ×2 files · ×2 uses

```tsx
export function UndoRedoButtons({ onUndo, onRedo, canUndo, canRedo }: {
  onUndo: () => void
  onRedo: () => void
  canUndo: boolean
  canRedo: boolean
})
```

**`centerNeeds`** · `src/frontend/components/ui/center.ts:9` · constant · ×2 files · ×2 uses

```ts
export const centerNeeds
```

What the chat in front needs: its top bar with the model name at its shortest. Measured by that bar, this until there is one.

**`enterMode`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:163-178` · function · ×2 files · ×2 uses

```ts
export function enterMode(tool: SnapViewKind, { path = lastToolPath(tool), repo = null, withCompanion = false }: Entering = {})
```

Open the tool in the sidebar as the mode of the tab in front, in place of the mode before.

**`isRemoveRowKey`** · `src/frontend/components/ui/CommandPicker.tsx:141-145` · function · ×2 files · ×2 uses

```tsx
export function isRemoveRowKey(event: KeyboardEvent<HTMLInputElement>): boolean
```

A bare Delete with the search caret at its end (before that it edits the search): the key that removes the highlighted row.

**`isSidebarTool`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:87-89` · function · ×2 files · ×2 uses

```ts
export function isSidebarTool(view: OpenView): boolean
```

**`leaveMode`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:203-212` · function · ×2 files · ×4 uses

```ts
export function leaveMode(): boolean
```

Close the mode of the tab in front with all it opened, and put the sidebar back. Tells whether there was one.

**`neighbourKey`** · `src/frontend/components/ui/CommandPicker.tsx:148-151` · function · ×2 files · ×2 uses

```tsx
export function neighbourKey(list: PickerKeyContext, key: string): string | undefined
```

The row after `key`, for the last one the row before it: where the highlight goes once `key`'s row is removed.

**`offerLostText`** · `src/frontend/components/ui/ReplacedTexts.tsx:26-28` · function · ×2 files · ×3 uses

```tsx
export function offerLostText(path: string, text: string, reason: LossReason): void
```

Tell the user why the file at `path` lacks their `text`. A blank `text` shows the message alone.

**`ownedViewId`** · `src/frontend/components/ui/snap-view/openViews.ts:141-143` · function · ×2 files · ×2 uses

```ts
export function ownedViewId(kind: string, owner: string): string
```

Id of the view of `kind` that tab `owner` renders itself, open or not.

**`returnView`** · `src/frontend/components/ui/snap-view/openViews.ts:265-267` · function · ×2 files · ×3 uses

```ts
export function returnView(id: string)
```

Give the view back to the tab that owns it, which shows it in full again.

**`rightPanel`** · `src/frontend/components/ui/center.ts:30-36` · constant · ×2 files · ×3 uses

```ts
export const rightPanel
```

The side panel of the tab in front, null before there is one.

**`showInSidebar`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:143-147` · function · ×2 files · ×3 uses

```ts
export function showInSidebar(id: string)
```

`dockInSidebar`, with the sidebar open and nothing over it.

**`sidebarToolKinds`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:79-81` · function · ×2 files · ×2 uses

```ts
export function sidebarToolKinds(): SnapViewKind[]
```

The kinds with a `sidebarTool`, in the order of their buttons.

**`surfaceClass`** · `src/frontend/components/ui/PillPopover.tsx:16` · constant · ×2 files · ×2 uses

```tsx
export const surfaceClass
```

Raised card look shared by the panel and anything shown beside it.

**`useAltKeyPicker`** · `src/frontend/components/ui/CommandPicker.tsx:463-476` · function · ×2 files · ×2 uses

```tsx
export function useAltKeyPicker(key: string, enabled = true): { open: boolean; show: () => void; close: () => void }
```

Open state of a `FloatingPicker` that Alt+`key` toggles in the active tab, except from a terminal.
Another tab coming to the front closes it.

**`useHasTopBarSlot`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:43-46` · function · ×2 files · ×2 uses

```tsx
export function useHasTopBarSlot(...names: TopBarSlotName[]): boolean
```

Whether every one of `names` has a mounted slot.

**`useInlineRename`** · `src/frontend/components/ui/file-tree/useInlineRename.ts:17-27` · function · ×2 files · ×2 uses

```ts
export function useInlineRename()
```

Renames one row at a time: `renameOf` gives the row with a unique `key` its `rename`, `start` begins with the row of that key.

**`useOpenItem`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:130-132` · function · ×2 files · ×2 uses

```tsx
export function useOpenItem(): (item: WorkspaceItem, inNewTab?: boolean) => void
```

Shows an item in the tabs, for the content of a view.

**`usePathTree`** · `src/frontend/components/ui/file-tree/useFileTree.ts:62-82` · function · ×2 files · ×2 uses

```ts
export function usePathTree(storageKey?: string): FileBranchController & { expanded: ReadonlySet<string> }
```

Open folders by path: all start collapsed, and collapsing one collapses what lies in it. With `storageKey` they are remembered on this device.

**`useShownModeKind`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:83-85` · function · ×2 files · ×2 uses

```ts
export function useShownModeKind(): string | null
```

The mode in the sidebar, null without one.

**`useSidebarView`** · `src/frontend/components/ui/snap-view/SidebarView.tsx:20-22` · function · ×2 files · ×2 uses

```tsx
export function useSidebarView(): OpenView | null
```

The view docked in the left sidebar, null without one.

**`BARLESS_CLASS`** · `src/frontend/components/ui/center.ts:45` · constant · ×1 files · ×2 uses

```ts
export const BARLESS_CLASS
```

Hides a bar of such a view. Touch keeps it: it has no key to close the view with.

**`BARRIER_PAD`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:36` · constant · ×1 files · ×2 uses

```tsx
export const BARRIER_PAD
```

**`BARRIER_TOP_PX`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:37` · constant · ×1 files · ×1 uses

```tsx
export const BARRIER_TOP_PX
```

**`CENTER_SURFACE_CLASS`** · `src/frontend/components/ui/CenterCard.tsx:11` · constant · ×1 files · ×1 uses

```tsx
export const CENTER_SURFACE_CLASS
```

For the surface a card may cover, the card directly follows it.

**`COMPOSER_CARD_CLASS`** · `src/frontend/components/ui/Composer.tsx:16` · constant · ×1 files · ×1 uses

```tsx
export const COMPOSER_CARD_CLASS
```

**`COMPOSER_ICON_BUTTON`** · `src/frontend/components/ui/Composer.tsx:10` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/components/ui/ComposerMicButton.tsx`](ui/ComposerMicButton.tsx.md#interface-COMPOSER_ICON_BUTTON)

**`COVERS_CENTER_CLASS`** · `src/frontend/components/ui/CenterCard.tsx:13` · constant · ×1 files · ×1 uses

```tsx
export const COVERS_CENTER_CLASS
```

Hides the surface before it.

**`CardMeta`** · `src/frontend/components/ui/ContainerCard.tsx:10-23` · function · ×1 files · ×1 uses

```tsx
export function CardMeta({ stage, trailing, trailingLabel }: {
  stage?: { label: string; failed: boolean }
  /** Shown at the right, e.g. tokens and cost. */
  trailing?: string | null
  trailingLabel: string
})
```

Renders nothing without a stage and a trailing text.

**`CenterCard`** · `src/frontend/components/ui/CenterCard.tsx:65-74` · function · ×1 files · ×2 uses

```tsx
export function CenterCard({ label, isOpen, onShut, children }: { label: string; isOpen: boolean; onShut: () => void; children: ReactNode })
```

`children` over the surface before it, a sibling with `CENTER_SURFACE_CLASS`. Unmount it on `onShut`, not when it closes.

**`ComposerEditor`** · `src/frontend/components/ui/ComposerEditor.tsx:77-166` · constant · ×1 files · ×1 uses

```tsx
export const ComposerEditor
```

A markdown editor for a composer's draft that grows with its text. Changed props keep caret and undo history.

**`ComposerSendButton`** · `src/frontend/components/ui/Composer.tsx:78-98` · function · ×1 files · ×1 uses

```tsx
export function ComposerSendButton({ isStreaming, busy, ready, hasFollowUp = false, canOpenNext = false, onStop, onSend }: { isStreaming?: boolean; busy?: boolean; ready: boolean; hasFollowUp?: boolean; canOpenNext?: boolean; onStop?: () => void; onSend: () => void })
```

Stop while streaming, a spinner while `busy`, else send, which a press reaches only when `ready`. `hasFollowUp` names Alt+Enter in the tooltip, `canOpenNext` Ctrl+Enter.

**`Container`** · `src/frontend/components/ui/ContainerCard.tsx:26-50` · function · ×1 files · ×4 uses

```tsx
export function Container({ label, count, meta, defaultOpen, children }: {
  label: string
  count: string
  meta: ReactNode
  defaultOpen: boolean
  children: ReactNode
})
```

A card whose title row opens and closes its content; the meta line always shows.

**`DEFAULT_DRAG_KIND`** · `src/frontend/components/ui/file-tree/FileTree.tsx:125` · constant · ×1 files · ×1 uses

```tsx
export const DEFAULT_DRAG_KIND
```

**`DataTableColumn`** · `src/frontend/components/ui/DataTable.tsx:11-17` · interface · ×1 files · ×2 uses

```tsx
export interface DataTableColumn<R extends Row = Row>
```

Plugins written by users pass these props and columns: add, never rename

**`EDITOR_INPUT_CLASS`** · `src/frontend/components/ui/EditorPage.tsx:9` · constant · ×1 files · ×4 uses

```tsx
export const EDITOR_INPUT_CLASS
```

**`EDITOR_TITLE_CLASS`** · `src/frontend/components/ui/EditorPage.tsx:10` · constant · ×1 files · ×1 uses

```tsx
export const EDITOR_TITLE_CLASS
```

**`FRAME_RADIUS_PX`** · `src/frontend/components/ui/snap-view/frame.ts:4` · constant · ×1 files · ×1 uses

```ts
export const FRAME_RADIUS_PX
```

**`FRAME_RESIZE_TICKS`** · `src/frontend/components/ui/snap-view/frame.ts:3` · constant · ×1 files · ×1 uses

```ts
export const FRAME_RESIZE_TICKS
```

SVG path of the resize ticks, in a 16 px box at the bottom right.

**`FileTreeCreateChoice`** · `src/frontend/components/ui/file-tree/FileTree.tsx:25-35` · interface · ×1 files · ×1 uses

```tsx
export interface FileTreeCreateChoice
```

A second input of a create form, e.g. the branch a new worktree starts from.

**`FindBar`** · `src/frontend/components/ui/FindBar.tsx:55-411` · function · ×1 files · ×1 uses

```tsx
export function FindBar()
```

Mount once per page. Enter and Shift+Enter step through the hits, a press elsewhere or Ctrl/Cmd+arrow changes the area,
Escape closes. The hits follow a changing page.

**`Ledge`** · `src/frontend/components/ui/snap-view/Ledge.tsx:26-71` · function · ×1 files · ×1 uses

```tsx
export function Ledge({ place, noun, onMove }: LedgeProps)
```

Its host is positioned and as wide as the view.

**`ListRowProps`** · `src/frontend/components/ui/ListRow.tsx:18-41` · interface · ×1 files · ×1 uses

```tsx
export interface ListRowProps
```

**`MARKDOWN_DRAFT`** · `src/frontend/components/ui/composerEditor/markdownDraft.ts:33-43` · constant · ×1 files · ×1 uses

```ts
export const MARKDOWN_DRAFT: Extension[]
```

Its keys run at `Prec.high`: a field's own keys need `Prec.highest` to come first.

**`MIN_CONTENT_PX`** · `src/frontend/components/ui/center.ts:11` · constant · ×1 files · ×1 uses

```ts
export const MIN_CONTENT_PX
```

Narrowest document or canvas in the left sidebar.

**`MIN_PANEL_PX`** · `src/frontend/components/ui/center.ts:17` · constant · ×1 files · ×1 uses

```ts
export const MIN_PANEL_PX
```

Narrowest right panel beside the center.

**`ModeKeys`** · `src/frontend/components/ui/snap-view/ModeKeys.tsx:37-73` · function · ×1 files · ×1 uses

```tsx
export function ModeKeys({ isEnabled, repoInFront }: { isEnabled: boolean; repoInFront: () => string | null })
```

`repoInFront` names the checkout of the project in front when no session tells it.

**`NOTEBOOK_PAGE`** · `src/frontend/components/ui/pages.ts:10` · constant · ×1 files · ×1 uses

```ts
export const NOTEBOOK_PAGE
```

The notebook's page: Neovim's, its cells scroll inside it.

**`NO_TOP_BAR_FIT`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:14` · constant · ×1 files · ×1 uses

```tsx
export const NO_TOP_BAR_FIT: TopBarFit
```

**`OVER_CENTER_CLASS`** · `src/frontend/components/ui/CenterCard.tsx:14` · constant · ×1 files · ×1 uses

```tsx
export const OVER_CENTER_CLASS
```

**`OpenItemProvider`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:127` · constant · ×1 files · ×2 uses

```tsx
export const OpenItemProvider
```

Lets `useOpenItem` work in the tabs and the app's sidebar.

**`OwnSnapContent`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:99-121` · function · ×1 files · ×2 uses

```tsx
export function OwnSnapContent({ id, isInFrame, children }: { id: string; isInFrame: boolean; children: ReactNode })
```

Content of the view `id` that the calling tab renders itself, so it keeps the tab's contexts and state wherever it shows.
The tab also renders a `SnapSlot` for the time no frame shows it; `isInFrame` tells whether one does.

**`PAGE_CLASS`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:40` · constant · ×1 files · ×1 uses

```tsx
export const PAGE_CLASS
```

**`PAGE_GUTTER`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:38` · constant · ×1 files · ×1 uses

```tsx
export const PAGE_GUTTER
```

**`PICKER_PANEL_RADIUS_PX`** · `src/frontend/components/ui/CommandPicker.tsx:27` · constant · ×1 files · ×1 uses

```tsx
export const PICKER_PANEL_RADIUS_PX
```

Corner radius of the preview window.

**`PREVIEW_PAGE`** · `src/frontend/components/ui/pages.ts:7` · constant · ×1 files · ×1 uses

```ts
export const PREVIEW_PAGE
```

The rendered Markdown's page.

**`PickerRowState`** · `src/frontend/components/ui/CommandPicker.tsx:33` · type · ×1 files · ×1 uses

```tsx
export type PickerRowState
```

Whether a picker shows every row of its query. After a failed search it may still show rows found without it.

**`ReplacedTexts`** · `src/frontend/components/ui/ReplacedTexts.tsx:52-60` · function · ×1 files · ×1 uses

```tsx
export function ReplacedTexts()
```

All open messages, rendered once for the whole app.

**`ResizeEdges`** · `src/frontend/components/ui/columnResize.tsx:46-56` · function · ×1 files · ×1 uses

```tsx
export function ResizeEdges({ onResizeStart }: { onResizeStart?: ResizeStart })
```

Drag strips on the side edges of the closest `relative` element, none without `onResizeStart`.

**`ResizeStart`** · `src/frontend/components/ui/columnResize.tsx:12` · type · ×1 files · ×1 uses

```tsx
export type ResizeStart
```

**`RowAction`** · `src/frontend/components/ui/ListRow.tsx:10-16` · interface · ×1 files · ×2 uses

```tsx
export interface RowAction
```

**`SaveAsModal`** · `src/frontend/components/ui/SaveAsModal.tsx:22-53` · function · ×1 files · ×1 uses

```tsx
export function SaveAsModal({ open, onClose, onSave, title = "Save Chat", icon = Save, error }: SaveAsModalProps)
```

**`SelectionCard`** · `src/frontend/components/ui/SelectionCard.tsx:22-58` · function · ×1 files · ×4 uses

```tsx
export function SelectionCard({ bounds, label, quote, onClose, onPressOutside = onClose, isHidden = false, children }: {
  bounds: DOMRect
  label: string
  /** The selected text, clipped to two lines. */
  quote: string
  onClose: () => void
  /** Called instead of `onClose` for a press outside, also one that starts the next selection. */
  onPressOutside?: () => void
  /** Hides the card but keeps the state of its content. */
  isHidden?: boolean
  children: ReactNode
})
```

**`SidebarTakeoverContent`** · `src/frontend/components/ui/SidebarTakeover.tsx:125-145` · function · ×1 files · ×2 uses

```tsx
export function SidebarTakeoverContent({ claim, title, detail, children }: {
  claim: SidebarClaim
  title: string
  /** Quiet second line, e.g. the branch. */
  detail?: string
  children: ReactNode
})
```

`children` filling the claimed sidebar under a bar with `title`, which leads back to the app's navigation.

**`SidebarTakeoverSlot`** · `src/frontend/components/ui/SidebarTakeover.tsx:115-122` · function · ×1 files · ×1 uses

```tsx
export function SidebarTakeoverSlot({ host }: { host: HTMLElement })
```

**`SidebarView`** · `src/frontend/components/ui/snap-view/SidebarView.tsx:25-54` · function · ×1 files · ×1 uses

```tsx
export function SidebarView({ view, onCollapse }: { view: OpenView; onCollapse: () => void })
```

`view` filling the left sidebar: one with a ledge has just that, any other that is no tool a bar with a button for `onCollapse`.

**`SnapContentLayer`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:135-146` · function · ×1 files · ×1 uses

```tsx
export function SnapContentLayer({ onOpenItem = openNothing }: { onOpenItem?: (item: WorkspaceItem, inNewTab?: boolean) => void })
```

The content of every open view, and of a closed stage until it slid away. Render it once, inside the providers the views need.

**`SnapParams`** · `src/frontend/components/ui/snap-view/openViews.ts:11-18` · interface · ×1 files · ×3 uses

```ts
export interface SnapParams
```

What a view shows; one kind shows the same `path` of the same project only once.

**`SnapWindows`** · `src/frontend/components/ui/snap-view/SnapWindows.tsx:201-242` · function · ×1 files · ×1 uses

```tsx
export function SnapWindows({ activeTabId, onOpenAsTab, onDockInSidebar, onDocked }: { activeTabId: string | null; onOpenAsTab: (view: OpenView) => void; onDockInSidebar: (view: OpenView) => void; onDocked?: (view: OpenView) => void })
```

Every floating view. `activeTabId` is the tab whose side panel takes a dropped one, `onDocked` hears of a view docked there or in the sidebar.

**`Stage`** · `src/frontend/components/ui/snap-view/Stage.tsx:32-48` · function · ×1 files · ×2 uses

```tsx
export function Stage({ children }: { children: ReactNode })
```

`children` with the enclosing tab's stage over them. The box around needs a position.

**`SubmitKey`** · `src/frontend/components/ui/ComposerEditor.tsx:43` · type · ×1 files · ×2 uses

```tsx
export type SubmitKey
```

The key that submitted the draft.

**`TREE_META_TEXT`** · `src/frontend/components/ui/TreeGuides.tsx:25` · constant · ×1 files · ×1 uses

```tsx
export const TREE_META_TEXT
```

**`TabView`** · `src/frontend/components/ui/snap-view/TabView.tsx:33-38` · function · ×1 files · ×1 uses

```tsx
export function TabView({ item }: { item: WorkspaceItem })
```

**`TopBar`** · `src/frontend/components/ui/top-bar/TopBar.tsx:178-204` · function · ×1 files · ×1 uses

```tsx
export function TopBar({ left, center, right, adaptive = false, isShown = true, onFit }: {
  left?: ReactNode
  center?: ReactNode
  right?: ReactNode
  adaptive?: boolean
  /** Whether its tab is in front: that bar is the CSS anchor `--top-bar`. */
  isShown?: boolean
  onFit?: (fit: TopBarFit) => void
})
```

A toolbar floating over the workspace, whose content scrolls on underneath. Every control lies in a `TopBarPill` or a `TopBarTransparent`.

- `center` stays in the middle until a side outgrows its half. The bar is a size container, so a caller can hide controls in a narrow one
- `adaptive`, a chat's bar: measured against the turn cards under it it reports the `TopBarFit` to `onFit`, which the caller provides as `TopBarFitContext`.
  In front it also says what room the chat needs (`centerNeeds`)

**`TopBarFit`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:12` · interface · ×1 files · ×1 uses

```tsx
export interface TopBarFit
```

What of a bar would cover the chat column under it.

- `left`, `right`: that side in full, so it collapses
- `card`: a side even collapsed, so the bar shows everything in full and the page starts below it

**`TopBarFitContext`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:17` · constant · ×1 files · ×2 uses

```tsx
export const TopBarFitContext
```

The surrounding bar's fit; null outside a bar, where controls stay expanded.

**`TopBarTransparent`** · `src/frontend/components/ui/top-bar/TopBar.tsx:214-216` · function · ×1 files · ×14 uses

```tsx
export function TopBarTransparent({ children, ref, fitIgnore = false }: { children?: ReactNode; ref?: Ref<HTMLDivElement>; fitIgnore?: boolean })
```

Holds icon buttons without a backing, hidden when empty. With `fitIgnore` an adaptive bar does not count its room, for a control invisible until hovered: a narrow bar drops it.

**`TreeActionButton`** · `src/frontend/components/ui/file-tree/FileTree.tsx:146-157` · function · ×1 files · ×4 uses

```tsx
export function TreeActionButton({ icon: Icon, label, onClick, disabled, danger }: {
  icon: ElementType
  label: string
  onClick: () => void
  disabled?: boolean
  danger?: boolean
})
```

A row's small icon button.

**`TreeMetaColumn`** · `src/frontend/components/ui/TreeGuides.tsx:117` · interface · ×1 files · ×1 uses

```tsx
export interface TreeMetaColumn<Key extends string = string>
```

A right-aligned meta column, `chars` characters wide.

**`TreeMetaHeaders`** · `src/frontend/components/ui/TreeGuides.tsx:145-147` · function · ×1 files · ×1 uses

```tsx
export function TreeMetaHeaders<Key extends string>(props: TreeMetaProps<Key>)
```

The headers of the meta columns, lined up with the values below.

**`TreeMetaValues`** · `src/frontend/components/ui/TreeGuides.tsx:140-142` · function · ×1 files · ×1 uses

```tsx
export function TreeMetaValues<Key extends string>({ texts, ...props }: TreeMetaProps<Key> & { texts: Record<Key, ReactNode> })
```

A row's meta values, each in its column.

**`WindowHeader`** · `src/frontend/components/ui/FloatingWindow.tsx:68-70` · function · ×1 files · ×1 uses

```tsx
export function WindowHeader(props: WindowHeaderProps)
```

The header of a floating window, for content that decides itself what it shows. Outside a window it has no close button.

**`WorktreesIcon`** · `src/frontend/components/ui/WorktreesIcon.tsx:2-16` · function · ×1 files · ×1 uses

```tsx
export function WorktreesIcon({ className }: { className?: string })
```

Icon of one node branching into three, drawn like lucide icons.

**`centerCardClass`** · `src/frontend/components/ui/CenterCard.tsx:17-21` · function · ×1 files · ×1 uses

```tsx
export function centerCardClass({ isOver, isLaidOver, isOpen }: { isOver: boolean; isLaidOver: boolean; isOpen: boolean }): string
```

Place of a card that is or was over the center, and what it does to the surface beneath.

**`centerGrowth`** · `src/frontend/components/ui/center.ts:42` · constant · ×1 files · ×1 uses

```ts
export const centerGrowth
```

How much wider the center gets until the left sidebar reaches the place it eases to: negative while that opens, 0 at rest.

**`closePagesOverCompanion`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:190-200` · function · ×1 files · ×1 uses

```ts
export function closePagesOverCompanion(): boolean
```

Close what was opened from the mode over its companion. Tells whether there was anything.

**`closeSavedView`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:54-64` · function · ×1 files · ×1 uses

```ts
export async function closeSavedView(view: OpenView, kind: SnapViewKind, onClosed?: () => void): Promise<void>
```

Close the view once its kind saved it, then call `onClosed`. It stays when the save is refused or it shows something else by then.

**`closeViewsOfTab`** · `src/frontend/components/ui/snap-view/openViews.ts:282-285` · function · ×1 files · ×1 uses

```ts
export function closeViewsOfTab(tabId: string)
```

For a tab the user closes: closes the views docked in it and its own one.

**`continueListOrBreakLine`** · `src/frontend/components/ui/composerEditor/markdownEditing.ts:40-42` · function · ×1 files · ×1 uses

```ts
export function continueListOrBreakLine(view: EditorView): boolean
```

Starts the next item in a list, else a new line.

**`dockView`** · `src/frontend/components/ui/snap-view/openViews.ts:168-174` · function · ×1 files · ×1 uses

```ts
export function dockView(id: string, dock: string, { isCovering = false } = {})
```

Show the open view in front in the side panel of tab `dock`, or in the left sidebar (`SIDEBAR_DOCK`), whose view before it floats again or, with `isCovering`, returns once this one leaves.

**`findView`** · `src/frontend/components/ui/snap-view/openViews.ts:111-113` · function · ×1 files · ×1 uses

```ts
export function findView(kind: string, { path, projectSlug }: SnapParams): OpenView | undefined
```

The open view of `kind` that shows `params`.

**`floatOwnView`** · `src/frontend/components/ui/snap-view/openViews.ts:146-152` · function · ×1 files · ×1 uses

```ts
export function floatOwnView(kind: string, owner: string, params: SnapParams, rect?: SnapRect): string
```

Show the view that tab `owner` renders itself as a window on top. Returns its id.

**`floatView`** · `src/frontend/components/ui/snap-view/openViews.ts:162-165` · function · ×1 files · ×2 uses

```ts
export function floatView(id: string, rect?: SnapRect): string
```

Show the open view as a window on top, at `rect` or its last place. Returns its id.

**`isCoveredInSidebar`** · `src/frontend/components/ui/snap-view/openViews.ts:58-60` · function · ×1 files · ×1 uses

```ts
export function isCoveredInSidebar(view: OpenView): boolean
```

Whether a tool took the view's place in the left sidebar.

**`isInWindow`** · `src/frontend/components/ui/snap-view/ModeKeys.tsx:17-21` · function · ×1 files · ×1 uses

```tsx
export function isInWindow(target: EventTarget | null): boolean
```

Whether `target` lies in a floating window, whose Escape is its own.

**`isModeOpen`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:187` · constant · ×1 files · ×1 uses

```ts
export const isModeOpen
```

**`lastModeRepo`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:75` · constant · ×1 files · ×1 uses

```ts
export const lastModeRepo
```

The checkout a mode was last opened for, null before the first.

**`leftCover`** · `src/frontend/components/ui/center.ts:27` · constant · ×1 files · ×2 uses

```ts
export const leftCover
```

The left sidebar while it holds content, else null.

**`linesReplacedBy`** · `src/frontend/components/ui/ReplacedTexts.tsx:31-39` · function · ×1 files · ×1 uses

```tsx
export function linesReplacedBy(theirs: string, mine: string): string
```

The lines of `mine` from the first to the last one that differs from `theirs`.

**`mathRanges`** · `src/frontend/components/ui/composerEditor/liveMath.ts:54-62` · function · ×1 files · ×1 uses

```ts
export function mathRanges(state: EditorState): MathRange[]
```

The formulas outside of code, in document order.

**`modeRepo`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:72` · constant · ×1 files · ×2 uses

```ts
export const modeRepo
```

`useModeRepo` outside of rendering.

**`offerReplacedText`** · `src/frontend/components/ui/ReplacedTexts.tsx:42-47` · function · ×1 files · ×2 uses

```tsx
export function offerReplacedText(path: string, mine: string, theirs: string): boolean
```

Show what of `mine` the text `theirs` replaced in the file at `path`. False when that is no text, e.g. for removed lines.

**`openSidebarTool`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:259-262` · function · ×1 files · ×1 uses

```ts
export function openSidebarTool(tool: SnapViewKind, path: string)
```

Show the tool at `path` as the mode of the tab in front.

**`openView`** · `src/frontend/components/ui/snap-view/openViews.ts:128-138` · function · ×1 files · ×1 uses

```ts
export function openView(kind: string, params: SnapParams, rect?: SnapRect): string
```

Show a view of `kind` as a window on top, wherever it was open before; `rect` places it. An open one takes over the `repo` given. Returns its id.

**`relocateViewProject`** · `src/frontend/components/ui/snap-view/openViews.ts:288-294` · function · ×1 files · ×1 uses

```ts
export function relocateViewProject(oldSlug: string, newSlug: string)
```

Point the views of project `oldSlug` at `newSlug`, also where the slug is part of the path.

**`returnClosedView`** · `src/frontend/components/ui/snap-view/openViews.ts:270-273` · function · ×1 files · ×2 uses

```ts
export function returnClosedView(owner: string)
```

Give tab `owner` its own view back when that was closed; one still in a window or panel stays there.

**`returnToDefaultView`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:239-242` · function · ×1 files · ×1 uses

```ts
export function returnToDefaultView()
```

After the last thing over the tab's chat closed: put the side panel away, its tabs stay. With a view left in the sidebar nothing happens.

**`roundedPageClip`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:43-46` · function · ×1 files · ×1 uses

```tsx
export function roundedPageClip(width: string, { roundBottom = true, radius = "var(--radius-2xl)" }: { roundBottom?: boolean; radius?: string } = {}): string
```

`clip-path` that cuts a box to a centered `width` (CSS length) with rounded corners.

**`showStage`** · `src/frontend/components/ui/snap-view/content.ts:22-26` · function · ×1 files · ×3 uses

```ts
export function showStage({ kind }: SnapViewKind, params: Pick<SnapParams, "path" | "title">)
```

Show `path` of `kind` in the middle of the tab in front, over its chat, or as a window without a tab.

**`sidebarContentWidth`** · `src/frontend/components/ui/center.ts:13-15` · function · ×1 files · ×1 uses

```ts
export function sidebarContentWidth(sharedWidth: number, share: number, widest: number): number
```

Width of content in the left sidebar: `share` of both, within what fits beside the center.

**`stepOutOfMode`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:234-236` · function · ×1 files · ×1 uses

```ts
export function stepOutOfMode(): boolean
```

Close the innermost thing over the tab's chat: pages beside a stage, what covers the chat, the pages of its mode, then the mode. Tells whether there was one.

**`stepOutOfTab`** · `src/frontend/components/ui/snap-view/content.ts:14` · constant · ×1 files · ×2 uses

```ts
export const stepOutOfTab
```

One step out of what the tab in front shows, null when it shows its chat alone. Escape takes it once no mode is open.

**`toolButton`** · `src/frontend/components/ui/ToolbarButtons.tsx:10` · constant · ×1 files · ×1 uses

```tsx
export const toolButton
```

**`uncoverCenter`** · `src/frontend/components/ui/center.ts:48-54` · function · ×1 files · ×1 uses

```ts
export function uncoverCenter({ isCenteredKept = false } = {}): boolean
```

Bring the center back into view, with `isCenteredKept` not from under a centered tab. Tells whether it was covered.

**`uncoverTab`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:231` · constant · ×1 files · ×1 uses

```ts
export const uncoverTab
```

Close what covers the whole tab in front. Tells whether there was anything.

**`useCenterCardWidth`** · `src/frontend/components/ui/CenterCard.tsx:32-62` · function · ×1 files · ×1 uses

```tsx
export function useCenterCardWidth(card: RefObject<HTMLElement | null>, isOver: boolean): { width: number; onArrived: () => void }
```

Width of a `card` over the center, its parent. `onArrived` belongs to its `SidePanel`: from then on the card goes along with the center.

**`useColumnWidth`** · `src/frontend/components/ui/columnResize.tsx:18-43` · function · ×1 files · ×1 uses

```tsx
export function useColumnWidth(): { width: number; startResize: ResizeStart }
```

The width shared by every `[data-chat-column]` box, at most that of its parent.
`startResize` goes on an edge's `onPointerDown`; both sides move equally.

**`useFrontContent`** · `src/frontend/components/ui/snap-view/content.ts:38-45` · function · ×1 files · ×1 uses

```ts
export function useFrontContent(kinds: readonly string[]): OpenView | null
```

The view of one of `kinds` that came to the front last, one on screen before a covered one; null without any.

**`useLaidOver`** · `src/frontend/components/ui/CenterCard.tsx:24-29` · function · ×1 files · ×1 uses

```tsx
export function useLaidOver(isOver: boolean, isOpen: boolean): { isLaidOver: boolean; onShut: () => void }
```

Whether a card lies over the center: until it slid off, so that the surface beneath is not laid out anew on the way. `onShut` ends it.

**`useModeRepo`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:78-80` · function · ×1 files · ×1 uses

```ts
export function useModeRepo(kind: string): string | null
```

The checkout the tool `kind` in the sidebar was opened for, null when it follows the session in front.

**`useOffersSidebar`** · `src/frontend/components/ui/SidebarTakeover.tsx:49-54` · function · ×1 files · ×1 uses

```tsx
export function useOffersSidebar()
```

Makes the sidebar claimable while the calling component, which draws it, is mounted.

**`useReportCovered`** · `src/frontend/components/ui/snap-view/content.ts:48-54` · function · ×1 files · ×1 uses

```ts
export function useReportCovered(id: string, isCovered: boolean)
```

Reports from a side panel whether something covers the view `id` docked in it.

**`useSidebarTakeover`** · `src/frontend/components/ui/SidebarTakeover.tsx:73-100` · function · ×1 files · ×1 uses

```tsx
export function useSidebarTakeover(view: RefObject<HTMLElement | null>, isInFront: boolean, onClose?: () => void): SidebarClaim | null
```

Claims the sidebar while `view` is on screen and `isInFront`; null where the app has none. With `onClose` (keep it stable) shutting the sidebar on the view's content closes the view.

**`viewTabItem`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:67-71` · function · ×1 files · ×1 uses

```ts
export function viewTabItem(definition: SnapViewKind, params: SnapParams): WorkspaceItem | null
```

What a tab shows for the view, null for one only its own tab renders.

**`watchOpenViews`** · `src/frontend/components/ui/snap-view/openViews.ts:312-326` · function · ×1 files · ×1 uses

```ts
export function watchOpenViews({ projectOf, showsFile }: { projectOf: (path: string, current: string | null) => string | null; showsFile: (view: OpenView) => boolean }): () => void
```

Bring back the views open before a reload and follow renamed and deleted files until the returned function runs.

- `projectOf` names the project of a file after its move
- `showsFile` tells whether a view's path is a file's, unlike e.g. a plugin's name
