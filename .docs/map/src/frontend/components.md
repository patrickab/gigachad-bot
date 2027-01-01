# `src/frontend/components`

Building blocks shared by all screens of the web app: general interface parts, content viewers and diagram parts.

Desktop screens, the phone UI and shared-link pages all use these components, so a control or document drawn with them looks and behaves the same on each. Some content goes around them: a shared file other than a canvas is drawn by the browser itself, and the phone has a message field of its own. Most parts serve several features, a few just one, and none imports a feature: usually the feature supplies the data and reacts to callbacks, while a few parts, such as the connection status, read app-wide state themselves.

The parts divide by what they show. `ui/` holds the controls and frames around content, such as buttons, dialogs, pickers, sidebars, the message editor and floating views that snap into the sidebar, side panel or a tab; `content/` shows the content itself, such as markdown, PDFs, charts and untrusted HTML; `diagram/` holds shared parts of diagrams of nested, connected cards, such as the nesting of cards, the routes of connections and the camera, and a frame for diagrams already drawn as pictures. Inside `ui/`, larger parts are layered on smaller ones, so a change to a shared base such as the modal backdrop or the pill popover reaches the dialogs or pickers built on it.

## Boundaries

- Of the frontend's own code, imports only its contexts, hooks, `lib` and the chat-ui package, never a feature or an app page
- Any feature, app page or phone screen of the frontend may use it
- Users' plugins pass props and columns to the data table: add to them, never rename (`src/frontend/components/ui/DataTable.tsx`)

## Where to change

- Change how markdown or formulas are rendered or edited in place: `src/frontend/components/content/LaTeXMarkdown.tsx`, `src/frontend/components/content/markdown`
- Change PDF page rendering, zoom or jumping to a spot: `src/frontend/components/content/PdfViewer.tsx`, `src/frontend/components/content/pdf`
- Change where dialogs and modal windows are centered or how they close: `src/frontend/components/ui/Dialog.tsx`, `src/frontend/components/ui/FloatingWindow.tsx`, `src/frontend/components/ui/ModalBackdrop.tsx`
- Change how floating views move, dock or snap into the sidebar, side panel or a tab: `src/frontend/components/ui/snap-view`
- Change how the searchable pickers open, filter or preview entries: `src/frontend/components/ui/CommandPicker.tsx`, `src/frontend/components/ui/PillPopover.tsx`
- Change the background shades of nested cards and columns: `src/frontend/components/ui/ElevatedContainer.tsx`

## Parent

- [`src/frontend/`](../frontend.md)

## Contents

| Name                                | Description |
| ----------------------------------- | --- |
| [`content/`](components/content.md) | Shared viewers for content anywhere in the app: markdown, PDFs, untrusted HTML, charts and a small assistant chat. |
| [`diagram/`](components/diagram.md) | Shared parts of the app's diagrams: the React Flow canvas, cards and connections, and a frame for drawn pictures. |
| [`ui/`](components/ui.md)           | The web frontend's shared interface parts: buttons, dialogs, popovers, pickers, sidebars, cards and the message editor. |

## Imports from

- [`src/frontend/contexts/`](contexts.md)
- [`src/frontend/hooks/`](hooks.md)
- [`src/frontend/lib/`](lib.md)
- [`src/frontend/lib/client/`](lib/client.md)
- [`src/frontend/lib/domain/`](lib/domain.md)
- [`src/frontend/lib/perf/`](lib/perf.md)
- [`src/frontend/lib/settings/`](lib/settings.md)
- [`src/frontend/lib/theme/`](lib/theme.md)
- [`src/frontend/packages/chat-ui/src/`](packages/chat-ui/src.md)

## Imported by

- [`src/frontend/app/`](app.md)
- [`src/frontend/app/_components/`](app/_components.md)
- [`src/frontend/app/m/canvas/`](app/m/canvas.md)
- [`src/frontend/app/share/`](app/share.md)
- [`src/frontend/features/chat/`](features/chat.md)
- [`src/frontend/features/chat/messages/`](features/chat/messages.md)
- [`src/frontend/features/conversation/`](features/conversation.md)
- [`src/frontend/features/conversation/composer/`](features/conversation/composer.md)
- [`src/frontend/features/conversation/preview/`](features/conversation/preview.md)
- [`src/frontend/features/conversation/tools/`](features/conversation/tools.md)
- [`src/frontend/features/editor/`](features/editor.md)
- [`src/frontend/features/editor/architecture/`](features/editor/architecture.md)
- [`src/frontend/features/editor/canvas/`](features/editor/canvas.md)
- [`src/frontend/features/editor/canvas/attachments/`](features/editor/canvas/attachments.md)
- [`src/frontend/features/editor/canvas/camera/`](features/editor/canvas/camera.md)
- [`src/frontend/features/editor/canvas/diagram/`](features/editor/canvas/diagram.md)
- [`src/frontend/features/editor/canvas/ink/`](features/editor/canvas/ink.md)
- [`src/frontend/features/editor/diff/`](features/editor/diff.md)
- [`src/frontend/features/editor/pdf/`](features/editor/pdf.md)
- [`src/frontend/features/factory/`](features/factory.md)
- [`src/frontend/features/factory/panel/`](features/factory/panel.md)
- [`src/frontend/features/factory/panel/planGraph/`](features/factory/panel/planGraph.md)
- [`src/frontend/features/factory/panel/setup/`](features/factory/panel/setup.md)
- [`src/frontend/features/latex/`](features/latex.md)
- [`src/frontend/features/latex/present/`](features/latex/present.md)
- [`src/frontend/features/memory/`](features/memory.md)
- [`src/frontend/features/mobile/`](features/mobile.md)
- [`src/frontend/features/mobile/canvas/`](features/mobile/canvas.md)
- [`src/frontend/features/mobile/chat/`](features/mobile/chat.md)
- [`src/frontend/features/mobile/factory/`](features/mobile/factory.md)
- [`src/frontend/features/mobile/files/`](features/mobile/files.md)
- [`src/frontend/features/mobile/new/`](features/mobile/new.md)
- [`src/frontend/features/mobile/review/`](features/mobile/review.md)
- [`src/frontend/features/mobile/sessions/`](features/mobile/sessions.md)
- [`src/frontend/features/mobile/thread/`](features/mobile/thread.md)
- [`src/frontend/features/mobile/workbench/`](features/mobile/workbench.md)
- [`src/frontend/features/navigation/`](features/navigation.md)
- [`src/frontend/features/notebook/`](features/notebook.md)
- [`src/frontend/features/pi/`](features/pi.md)
- [`src/frontend/features/pi/factory/`](features/pi/factory.md)
- [`src/frontend/features/pi/findings/`](features/pi/findings.md)
- [`src/frontend/features/pi/repo-map/`](features/pi/repo-map.md)
- [`src/frontend/features/plugins/`](features/plugins.md)
- [`src/frontend/features/projects/`](features/projects.md)
- [`src/frontend/features/schedules/`](features/schedules.md)
- [`src/frontend/features/settings/`](features/settings.md)
- [`src/frontend/features/sharing/`](features/sharing.md)
- [`src/frontend/features/sign-in/`](features/sign-in.md)
- [`src/frontend/features/store/`](features/store.md)
- [`src/frontend/features/threads/`](features/threads.md)
- [`src/frontend/features/workbench/`](features/workbench.md)
- [`src/frontend/features/zettelkasten/`](features/zettelkasten.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ErrorText`](components/ui/ErrorText.tsx.md#interface-ErrorText) | function | ×104 | ×342 |  | `src/frontend/components/ui/ErrorText.tsx:5-8` |
| [`LaTeXMarkdown`](components/content/LaTeXMarkdown.tsx.md#interface-LaTeXMarkdown) | constant | ×42 | ×69 | Render markdown with KaTeX math, diagrams and optional editing via `onContentChange`. | `src/frontend/components/content/LaTeXMarkdown.tsx:11-16` |
| [`IconButton`](components/ui/IconButton.tsx.md#interface-IconButton) | function | ×36 | ×73 |  | `src/frontend/components/ui/IconButton.tsx:21-33` |
| [`StatusDot`](components/ui/StatusDot.tsx.md#interface-StatusDot) | function | ×31 | ×40 |  | `src/frontend/components/ui/StatusDot.tsx:51-91` |
| [`LoadingPlaceholder`](components/ui/DocumentLoadState.tsx.md#interface-LoadingPlaceholder) | function | ×30 | ×39 | The performance record of a tab counts its content as missing while it holds `data-loading-placeholder` | `src/frontend/components/ui/DocumentLoadState.tsx:22-26` |
| [`FloatingWindow`](components/ui/FloatingWindow.tsx.md#interface-FloatingWindow) | function | ×17 | ×38 | A modal window centered over the app; a click beside it and Escape call `onClose`. | `src/frontend/components/ui/FloatingWindow.tsx:161-163` |
| [`StatusTone`](components/ui/StatusDot.tsx.md#interface-StatusTone) | type | ×13 | ×16 | `attention` waits on the user, `decision` on a choice of theirs, `landing` is finished work under review or merge. | `src/frontend/components/ui/StatusDot.tsx:6` |
| [`LoadFailure`](components/ui/DocumentLoadState.tsx.md#interface-LoadFailure) | function | ×12 | ×14 |  | `src/frontend/components/ui/DocumentLoadState.tsx:7-19` |
| [`ViewSwitch`](components/ui/ViewSwitch.tsx.md#interface-ViewSwitch) | function | ×12 | ×17 |  | `src/frontend/components/ui/ViewSwitch.tsx:11-36` |
| [`StyledSelect`](components/ui/StyledSelect.tsx.md#interface-StyledSelect) | function | ×11 | ×14 | Dropdown select with keyboard control: on the closed select the up and down arrows open the list, Home and End pick at… | `src/frontend/components/ui/StyledSelect.tsx:24-74` |
| [`defineSnapView`](components/ui/snap-view/defineSnapView.ts.md#interface-defineSnapView) | function | ×11 | ×23 |  | `src/frontend/components/ui/snap-view/defineSnapView.ts:50-53` |
| [`Disclosure`](components/ui/Disclosure.tsx.md#interface-Disclosure) | function | ×10 | ×32 | A row that opens and closes the content below it. The content is mounted only while open, so closing loses its state. | `src/frontend/components/ui/Disclosure.tsx:63-90` |
| [`LIBRARY_CLASS`](components/ui/Library.tsx.md#interface-LIBRARY_CLASS) | constant | ×10 | ×12 | The box around a library. Its parts take their layout from the width of this box. | `src/frontend/components/ui/Library.tsx:12` |
| [`LibraryNote`](components/ui/Library.tsx.md#interface-LibraryNote) | function | ×10 | ×40 | A quiet line in place of cards. | `src/frontend/components/ui/Library.tsx:39-41` |
| [`PRIMARY_BUTTON_CLASS`](components/ui/controlClasses.ts.md#interface-PRIMARY_BUTTON_CLASS) | constant | ×10 | ×12 |  | `src/frontend/components/ui/controlClasses.ts:8` |
| [`FileLinks`](components/content/markdown/loadRenderer.ts.md#interface-FileLinks) | re-export | ×9 | ×16 | from src/frontend/components/content/markdown/loadRenderer.ts | `src/frontend/components/content/LaTeXMarkdown.tsx:8` |
| [`FileLinks`](components/content/markdown/loadRenderer.ts.md#interface-FileLinks) | interface | ×9 | ×16 | Local file links of an agent answer: relative ones resolve against `base`, `open` shows the absolute path. | `src/frontend/components/content/markdown/loadRenderer.ts:5-9` |
| [`InTopBar`](components/ui/top-bar/TopBarSlots.tsx.md#interface-InTopBar) | function | ×9 | ×26 | Renders `children` into the `name` slot, or nothing while that slot is not mounted. | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:49-52` |
| [`MenuPopover`](components/ui/MenuPopover.tsx.md#interface-MenuPopover) | function | ×9 | ×18 | A trigger and its popover menu, closed by an outside press or Escape, which puts the focus back on the trigger. | `src/frontend/components/ui/MenuPopover.tsx:104-149` |
| [`showContent`](components/ui/snap-view/content.ts.md#interface-showContent) | function | ×9 | ×10 | Show `path` of `kind` beside the tab in front, in place of what an overview opened there before, or as a window without… | `src/frontend/components/ui/snap-view/content.ts:17-19` |
| [`FileTreeItem`](components/ui/file-tree/FileTree.tsx.md#interface-FileTreeItem) | interface | ×8 | ×31 |  | `src/frontend/components/ui/file-tree/FileTree.tsx:50-104` |
| [`InlineConfirm`](components/ui/InlineConfirm.tsx.md#interface-InlineConfirm) | function | ×8 | ×10 |  | `src/frontend/components/ui/InlineConfirm.tsx:9-31` |
| [`PlotElement`](components/content/PlotElement.tsx.md#interface-PlotElement) | constant | ×8 | ×10 | Memoized: a canvas renders its plots anew on every frame of a pan or zoom | `src/frontend/components/content/PlotElement.tsx:106-258` |
| [`navigateView`](components/ui/snap-view/openViews.ts.md#interface-navigateView) | function | ×8 | ×10 | Point the view at something else of its kind; its content stays mounted. | `src/frontend/components/ui/snap-view/openViews.ts:249-253` |
| [`usePillPopover`](components/ui/PillPopover.tsx.md#interface-usePillPopover) | function | ×8 | ×8 | Open state of a `PillPopover`: a press outside its trigger and panel or Escape closes it, closing puts focus inside the… | `src/frontend/components/ui/PillPopover.tsx:43-62` |
| [`LibraryPageHead`](components/ui/Library.tsx.md#interface-LibraryPageHead) | function | ×7 | ×8 | The top row of a card's page: where the page belongs and its actions. | `src/frontend/components/ui/Library.tsx:116-123` |
| [`LibraryScroll`](components/ui/Library.tsx.md#interface-LibraryScroll) | function | ×7 | ×18 | The scrolling part below the search or a page's head. | `src/frontend/components/ui/Library.tsx:34-36` |
| [`PillPopover`](components/ui/PillPopover.tsx.md#interface-PillPopover) | function | ×7 | ×14 | Pill trigger toggling an animated panel above or below it, `children` fill the panel. | `src/frontend/components/ui/PillPopover.tsx:83-161` |
| [`openViews`](components/ui/snap-view/openViews.ts.md#interface-openViews) | constant | ×7 | ×11 | In stacking order, the last one on top. | `src/frontend/components/ui/snap-view/openViews.ts:54` |
| [`useIsContentShown`](components/ui/snap-view/content.ts.md#interface-useIsContentShown) | function | ×7 | ×8 | Whether the view `id` can be seen: false beside a tab that is not in front or behind another tab of the side panel. | `src/frontend/components/ui/snap-view/content.ts:57-66` |
| [`CommandPicker`](components/ui/CommandPicker.tsx.md#interface-CommandPicker) | function | ×6 | ×6 | Picker behind a pill trigger: the list opens at the trigger, with a preview beside that. | `src/frontend/components/ui/CommandPicker.tsx:395-425` |
| [`ErrorBoundary`](components/ui/ErrorBoundary.tsx.md#interface-ErrorBoundary) | class | ×6 | ×14 |  | `src/frontend/components/ui/ErrorBoundary.tsx:15-45` |
| [`Passages`](components/content/passages/Passages.tsx.md#interface-Passages) | function | ×6 | ×6 |  | `src/frontend/components/content/passages/Passages.tsx:62-178` |
| [`QUIET_BUTTON_CLASS`](components/ui/controlClasses.ts.md#interface-QUIET_BUTTON_CLASS) | constant | ×6 | ×11 |  | `src/frontend/components/ui/controlClasses.ts:10` |
| [`ROW_SWITCH_CLASSES`](components/ui/ViewSwitch.tsx.md#interface-ROW_SWITCH_CLASSES) | constant | ×6 | ×6 | The look of a switch in a sidebar's row: text alone, the chosen option brighter. | `src/frontend/components/ui/ViewSwitch.tsx:5-9` |
| [`SidePanelScroll`](components/ui/SidePanel.tsx.md#interface-SidePanelScroll) | function | ×6 | ×12 | The vertical scroll area of a sidebar; its thumb shows while hovered or scrolling and takes no width. `className`… | `src/frontend/components/ui/SidePanel.tsx:273-352` |
| [`Switch`](components/ui/Switch.tsx.md#interface-Switch) | function | ×6 | ×6 |  | `src/frontend/components/ui/Switch.tsx:6-22` |
| [`ToolButton`](components/ui/ToolbarButtons.tsx.md#interface-ToolButton) | function | ×6 | ×14 | Icon-only button. `active` draws it as the selected tool, `toggle` also reports that to a screen reader. | `src/frontend/components/ui/ToolbarButtons.tsx:13-24` |
| [`TopBarSlot`](components/ui/top-bar/TopBarSlots.tsx.md#interface-TopBarSlot) | function | ×6 | ×46 | Registers the element `children` puts `ref` on as the `name` slot of the nearest provider. | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:31-35` |
| [`closeView`](components/ui/snap-view/openViews.ts.md#interface-closeView) | function | ×6 | ×6 | Close the view wherever it shows; one that its tab renders is only put away. | `src/frontend/components/ui/snap-view/openViews.ts:261-265` |
| [`useIsToolShown`](components/ui/snap-view/sidebarTools.ts.md#interface-useIsToolShown) | function | ×6 | ×6 | Whether the tool's view `id` can be seen: false in a collapsed sidebar or a tab that is not in front. | `src/frontend/components/ui/snap-view/sidebarTools.ts:100-105` |
| [`AskProps`](components/content/passages/Passages.tsx.md#interface-AskProps) | interface | ×5 | ×6 |  | `src/frontend/components/content/passages/Passages.tsx:30` |
| [`Collapse`](components/ui/Collapse.tsx.md#interface-Collapse) | function | ×5 | ×10 |  | `src/frontend/components/ui/Collapse.tsx:16-36` |
| [`FileImage`](components/content/MissingFile.tsx.md#interface-FileImage) | function | ×5 | ×5 |  | `src/frontend/components/content/MissingFile.tsx:44-49` |
| [`LibrarySearch`](components/ui/Library.tsx.md#interface-LibrarySearch) | function | ×5 | ×5 |  | `src/frontend/components/ui/Library.tsx:23-31` |
| [`OpenView`](components/ui/snap-view/openViews.ts.md#interface-OpenView) | interface | ×5 | ×6 |  | `src/frontend/components/ui/snap-view/openViews.ts:19-37` |
| [`PickerGroup`](components/ui/CommandPicker.tsx.md#interface-PickerGroup) | interface | ×5 | ×7 | Section of a picker list, headed by its `label`. | `src/frontend/components/ui/CommandPicker.tsx:30` |
| [`SEPARATOR`](components/ui/ToolbarButtons.tsx.md#interface-SEPARATOR) | constant | ×5 | ×8 |  | `src/frontend/components/ui/ToolbarButtons.tsx:8` |
| [`TopBarSlotProvider`](components/ui/top-bar/TopBarSlots.tsx.md#interface-TopBarSlotProvider) | function | ×5 | ×10 | A scope of slots: what lies inside sees only the slots registered inside. | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:20-28` |
| [`useShownContent`](components/ui/snap-view/content.ts.md#interface-useShownContent) | function | ×5 | ×5 | The `path` of `kind` last opened beside the tab in front or in a window, null without one. | `src/frontend/components/ui/snap-view/content.ts:29-32` |
| [`useUnchangedValue`](components/diagram/useUnchangedItems.ts.md#interface-useUnchangedValue) | function | ×5 | ×7 | The value given in the render before while its content is the same, else the new one. Memoize `value`: each new object… | `src/frontend/components/diagram/useUnchangedItems.ts:54-57` |
| [`CommentTray`](components/content/passages/CommentTray.tsx.md#interface-CommentTray) | function | ×4 | ×4 |  | `src/frontend/components/content/passages/CommentTray.tsx:15-53` |
| [`Field`](components/ui/Field.tsx.md#interface-Field) | function | ×4 | ×14 |  | `src/frontend/components/ui/Field.tsx:11-19` |
| [`FileTree`](components/ui/file-tree/FileTree.tsx.md#interface-FileTree) | function | ×4 | ×7 | Shows `items` as a tree. A failed create, move or rename shows its reason in the tree. | `src/frontend/components/ui/file-tree/FileTree.tsx:490-519` |
| [`FloatingPicker`](components/ui/CommandPicker.tsx.md#interface-FloatingPicker) | function | ×4 | ×4 | Picker without a trigger, open while mounted: the list docks under the top bar's left end, or beside its preview. | `src/frontend/components/ui/CommandPicker.tsx:479-487` |
| [`HtmlFrame`](components/content/HtmlFrame.tsx.md#interface-HtmlFrame) | function | ×4 | ×4 |  | `src/frontend/components/content/HtmlFrame.tsx:53-87` |
| [`ICON_BUTTON_CLASS`](components/ui/controlClasses.ts.md#interface-ICON_BUTTON_CLASS) | constant | ×4 | ×5 |  | `src/frontend/components/ui/controlClasses.ts:12` |
| [`LIBRARY_ICON_CLASS`](components/ui/Library.tsx.md#interface-LIBRARY_ICON_CLASS) | constant | ×4 | ×9 | Icon buttons on a card or a section's row. | `src/frontend/components/ui/Library.tsx:16` |
| [`LazyPdfViewer`](components/content/LazyPdfViewer.tsx.md#interface-LazyPdfViewer) | constant | ×4 | ×4 | Import both only from here: one static import puts react-pdf and pdf.js back into the importer's bundle | `src/frontend/components/content/LazyPdfViewer.tsx:10` |
| [`LibrarySection`](components/ui/Library.tsx.md#interface-LibrarySection) | function | ×4 | ×10 | Cards under a name that folds them away. | `src/frontend/components/ui/Library.tsx:44-60` |
| [`PdfDocument`](components/content/pdf/pdfLayout.ts.md#interface-PdfDocument) | type | ×4 | ×7 |  | `src/frontend/components/content/pdf/pdfLayout.ts:4` |
| [`PillTabs`](components/ui/PillTabs.tsx.md#interface-PillTabs) | function | ×4 | ×4 | A row of rounded pill buttons choosing one of `options`; an option with `close` gets a close button after its pill.… | `src/frontend/components/ui/PillTabs.tsx:38-97` |
| [`PopoverSelector`](components/ui/PopoverSelector.tsx.md#interface-PopoverSelector) | function | ×4 | ×4 | Pill trigger opening a list to pick one item from. The up and down arrows move through the items, Enter or Space picks,… | `src/frontend/components/ui/PopoverSelector.tsx:56-147` |
| [`SIDEBAR_CARD_CLASS`](components/ui/SidePanel.tsx.md#interface-SIDEBAR_CARD_CLASS) | constant | ×4 | ×4 | Look of a sidebar card, for every floating card that should read as one. | `src/frontend/components/ui/SidePanel.tsx:84` |
| [`SidePanel`](components/ui/SidePanel.tsx.md#interface-SidePanel) | function | ×4 | ×8 | A sidebar card at the `side` edge of the window, or a sheet at the bottom of its column. Scrolling content goes in a… | `src/frontend/components/ui/SidePanel.tsx:218-263` |
| [`VisualOutputs`](components/content/VisualActions.tsx.md#interface-VisualOutputs) | function | ×4 | ×8 | Marks `children` as the output of a chat or thread, whose visuals can be saved. | `src/frontend/components/content/VisualActions.tsx:32-34` |
| [`frontTab`](components/ui/snap-view/content.ts.md#interface-frontTab) | constant | ×4 | ×6 | Id of the tab in front, null before there is one; set by the app. | `src/frontend/components/ui/snap-view/content.ts:11` |
| [`isResizing`](components/ui/center.ts.md#interface-isResizing) | constant | ×4 | ×7 | While the user drags the edge of a sidebar or the seam between document and editor. | `src/frontend/components/ui/center.ts:77` |
| [`openSnapView`](components/ui/snap-view/defineSnapView.ts.md#interface-openSnapView) | function | ×4 | ×4 | Show the view as a window on top, wherever it was open before; `rect` places it. Returns its id. | `src/frontend/components/ui/snap-view/defineSnapView.ts:73-75` |
| [`snapViewKind`](components/ui/snap-view/defineSnapView.ts.md#interface-snapViewKind) | function | ×4 | ×5 | The definition of an open view, undefined for one stored by a version that had another kind. | `src/frontend/components/ui/snap-view/defineSnapView.ts:63-65` |
| [`useDetachDrag`](components/ui/snap-view/detachDrag.ts.md#interface-useDetachDrag) | function | ×4 | ×5 | The press handler of a handle that takes a view out of its place. Once it popped free, `onDetach` opens its window at… | `src/frontend/components/ui/snap-view/detachDrag.ts:83-125` |
| [`useReportPreview`](components/ui/CommandPicker.tsx.md#interface-useReportPreview) | function | ×4 | ×4 | Tell the picker around a preview that loads by itself that the preview shows its content. | `src/frontend/components/ui/CommandPicker.tsx:74-77` |
| [`useTopBarFit`](components/ui/top-bar/TopBarFit.tsx.md#interface-useTopBarFit) | function | ×4 | ×4 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:19-21` |
| [`COMPOSER_ICON_BUTTON`](components/ui/ComposerMicButton.tsx.md#interface-COMPOSER_ICON_BUTTON) | constant | ×3 | ×3 |  | `src/frontend/components/ui/ComposerMicButton.tsx:8` |
| [`ConfirmDialog`](components/ui/Dialog.tsx.md#interface-ConfirmDialog) | function | ×3 | ×4 |  | `src/frontend/components/ui/Dialog.tsx:12-44` |
| [`EditorPage`](components/ui/EditorPage.tsx.md#interface-EditorPage) | function | ×3 | ×6 |  | `src/frontend/components/ui/EditorPage.tsx:12-34` |
| [`EditorProperty`](components/ui/EditorPage.tsx.md#interface-EditorProperty) | function | ×3 | ×26 |  | `src/frontend/components/ui/EditorPage.tsx:36-43` |
| [`ElevatedContainer`](components/ui/ElevatedContainer.tsx.md#interface-ElevatedContainer) | function | ×3 | ×10 |  | `src/frontend/components/ui/ElevatedContainer.tsx:22-43` |
| [`ElevationProvider`](components/ui/ElevatedContainer.tsx.md#interface-ElevationProvider) | function | ×3 | ×6 | Starts the nesting of the containers below at `base`. | `src/frontend/components/ui/ElevatedContainer.tsx:13-15` |
| [`FIELD_CLASS`](components/ui/controlClasses.ts.md#interface-FIELD_CLASS) | constant | ×3 | ×7 |  | `src/frontend/components/ui/controlClasses.ts:3` |
| [`InlineText`](components/ui/InlineText.tsx.md#interface-InlineText) | function | ×3 | ×6 | Text edited in place: a click or Enter opens the editor, Enter or leaving saves, Esc cancels. | `src/frontend/components/ui/InlineText.tsx:30-139` |
| [`LibraryCard`](components/ui/Library.tsx.md#interface-LibraryCard) | function | ×3 | ×4 | An entry that opens something as a whole: title, summary and a quiet last line. | `src/frontend/components/ui/Library.tsx:73-113` |
| [`ListRow`](components/ui/ListRow.tsx.md#interface-ListRow) | function | ×3 | ×4 |  | `src/frontend/components/ui/ListRow.tsx:44-70` |
| [`MissingFile`](components/content/MissingFile.tsx.md#interface-MissingFile) | function | ×3 | ×3 | Says that the file `name` is missing; `fontSize` (px) scales the whole notice. | `src/frontend/components/content/MissingFile.tsx:10-22` |
| [`PanelToggleButton`](components/ui/PanelToggleButton.tsx.md#interface-PanelToggleButton) | function | ×3 | ×6 |  | `src/frontend/components/ui/PanelToggleButton.tsx:9-26` |
| [`PictureHost`](components/diagram/PictureHost.tsx.md#interface-PictureHost) | function | ×3 | ×6 | A `div` that a drawn diagram inside it fills while `isFilled`; the box needs a height of its own then. | `src/frontend/components/diagram/PictureHost.tsx:18-24` |
| [`Placement`](components/ui/TreeGuides.tsx.md#interface-Placement) | interface | ×3 | ×7 | Where a row sits in the tree; `continues` tells per level above whether its guide runs on past the row. | `src/frontend/components/ui/TreeGuides.tsx:28` |
| [`RENDER_WIDTH`](components/content/pdf/pdfLayout.ts.md#interface-RENDER_WIDTH) | constant | ×3 | ×3 | Widest a page draws at zoom 1, in px. | `src/frontend/components/content/pdf/pdfLayout.ts:8` |
| [`ROOT_PLACEMENT`](components/ui/TreeGuides.tsx.md#interface-ROOT_PLACEMENT) | constant | ×3 | ×4 |  | `src/frontend/components/ui/TreeGuides.tsx:30` |
| [`SIDE_CARD_INSET_PX`](components/ui/SidePanel.tsx.md#interface-SIDE_CARD_INSET_PX) | constant | ×3 | ×6 | Distances of an open card to the window's edges: `mt-3.5`, `mb-5` and the gutter. | `src/frontend/components/ui/SidePanel.tsx:15` |
| [`SMALL_FIELD_CLASS`](components/ui/controlClasses.ts.md#interface-SMALL_FIELD_CLASS) | constant | ×3 | ×5 | For a field within a menu or popover. | `src/frontend/components/ui/controlClasses.ts:6` |
| [`SessionCard`](components/ui/SessionCard.tsx.md#interface-SessionCard) | function | ×3 | ×3 |  | `src/frontend/components/ui/SessionCard.tsx:20-36` |
| [`Skeleton`](components/ui/Skeleton.tsx.md#interface-Skeleton) | function | ×3 | ×3 |  | `src/frontend/components/ui/Skeleton.tsx:8-17` |
| [`SnapRect`](components/ui/snap-view/openViews.ts.md#interface-SnapRect) | interface | ×3 | ×4 |  | `src/frontend/components/ui/snap-view/openViews.ts:7` |
| [`SnapSlot`](components/ui/snap-view/SnapContent.tsx.md#interface-SnapSlot) | function | ×3 | ×9 | Where the content of view `id` shows. Of several, the one `isFront` or else the one mounted last holds it; when that… | `src/frontend/components/ui/snap-view/SnapContent.tsx:51-68` |
| [`Spinner`](components/ui/Spinner.tsx.md#interface-Spinner) | function | ×3 | ×5 |  | `src/frontend/components/ui/Spinner.tsx:6-12` |
| [`TREE_LABEL_TEXT`](components/ui/TreeGuides.tsx.md#interface-TREE_LABEL_TEXT) | constant | ×3 | ×5 | A row's label text; the caller adds its ink. | `src/frontend/components/ui/TreeGuides.tsx:24` |
| [`TREE_LINE_HEIGHT_PX`](components/ui/TreeGuides.tsx.md#interface-TREE_LINE_HEIGHT_PX) | constant | ×3 | ×6 | One line of a row. | `src/frontend/components/ui/TreeGuides.tsx:12` |
| [`TREE_ROW`](components/ui/TreeGuides.tsx.md#interface-TREE_ROW) | constant | ×3 | ×3 | A row's frame. | `src/frontend/components/ui/TreeGuides.tsx:22` |
| [`TreeChevron`](components/ui/TreeGuides.tsx.md#interface-TreeChevron) | function | ×3 | ×4 | A chevron that turns while its row is open. | `src/frontend/components/ui/TreeGuides.tsx:64-66` |
| [`TreeLead`](components/ui/TreeGuides.tsx.md#interface-TreeLead) | function | ×3 | ×4 | All a row shows left of its text: guides, its `mark` (a `TreeMark`) and a `chevron`, whose box also covers the mark. | `src/frontend/components/ui/TreeGuides.tsx:86-114` |
| [`TreeMark`](components/ui/TreeGuides.tsx.md#interface-TreeMark) | function | ×3 | ×8 | A row's mark, e.g. a status glyph, centred in the slot at `depth`; with `label` it is an image of that name. | `src/frontend/components/ui/TreeGuides.tsx:69-83` |
| [`WholeOutput`](components/content/WholeOutput.tsx.md#interface-WholeOutput) | function | ×3 | ×6 |  | `src/frontend/components/content/WholeOutput.tsx:10-18` |
| [`centerNeeds`](components/ui/center.ts.md#interface-centerNeeds) | constant | ×3 | ×3 | What the chat in front needs: its top bar with the model name at its shortest. Measured by that bar, this until there… | `src/frontend/components/ui/center.ts:9` |
| [`centerYield`](components/ui/center.ts.md#interface-centerYield) | constant | ×3 | ×4 | Runs when the user pushes the sidebar of this side over the center, in place of covering it. Null: the sidebar covers… | `src/frontend/components/ui/center.ts:59` |
| [`childPlacement`](components/ui/TreeGuides.tsx.md#interface-childPlacement) | function | ×3 | ×7 |  | `src/frontend/components/ui/TreeGuides.tsx:32-35` |
| [`commentsFor`](components/content/passages/commentStore.ts.md#interface-commentsFor) | function | ×3 | ×4 |  | `src/frontend/components/content/passages/commentStore.ts:29-36` |
| [`floatViewsOfTab`](components/ui/snap-view/openViews.ts.md#interface-floatViewsOfTab) | function | ×3 | ×3 | For a tab that goes without the user closing it: the views docked in it become windows, its own one goes with it. | `src/frontend/components/ui/snap-view/openViews.ts:279-282` |
| [`isSidebarBeside`](components/ui/center.ts.md#interface-isSidebarBeside) | constant | ×3 | ×4 | The left sidebar lies open beside the center. A right panel dragged over the center then meets it, and both look like… | `src/frontend/components/ui/center.ts:41` |
| [`loadMarkdownRenderer`](components/content/markdown/loadRenderer.ts.md#interface-loadMarkdownRenderer) | function | ×3 | ×3 | Load the renderer unless it is there; a load that failed is tried again by the next call. | `src/frontend/components/content/markdown/loadRenderer.ts:50-53` |
| [`rightPanel`](components/ui/center.ts.md#interface-rightPanel) | constant | ×3 | ×4 | The side panel of the tab in front, null before there is one. | `src/frontend/components/ui/center.ts:30-38` |
| [`sidebarTakeover`](components/ui/SidebarTakeover.tsx.md#interface-sidebarTakeover) | constant | ×3 | ×6 |  | `src/frontend/components/ui/SidebarTakeover.tsx:28` |
| [`textStartPx`](components/ui/TreeGuides.tsx.md#interface-textStartPx) | constant | ×3 | ×8 | Where a row's text starts after `slots` mark-wide slots (its mark, a chevron). | `src/frontend/components/ui/TreeGuides.tsx:38` |
| [`toggleMode`](components/ui/snap-view/sidebarTools.ts.md#interface-toggleMode) | function | ×3 | ×3 | Enter the mode, or leave it when it is on screen, with `isOfRepo` only for the same `repo`. A tool in a window closes,… | `src/frontend/components/ui/snap-view/sidebarTools.ts:244-254` |
| [`useDiagramDetail`](components/diagram/useDiagramDetail.ts.md#interface-useDiagramDetail) | constant | ×3 | ×3 | The detail level of the surrounding `DiagramSurface`, `full` outside of one. | `src/frontend/components/diagram/useDiagramDetail.ts:23` |
| [`useFileTree`](components/ui/file-tree/useFileTree.ts.md#interface-useFileTree) | function | ×3 | ×3 | Open branches by id. With `storageKey` they are remembered on this device and shared by the trees with that key. | `src/frontend/components/ui/file-tree/useFileTree.ts:26-50` |
| [`useLoadFailure`](components/content/MissingFile.tsx.md#interface-useLoadFailure) | function | ×3 | ×3 |  | `src/frontend/components/content/MissingFile.tsx:29-35` |
| [`useProjectFilter`](components/ui/CommandPicker.tsx.md#interface-useProjectFilter) | function | ×3 | ×3 | Filter of a picker that Tab / Shift+Tab cycles through "All", `projects` and `extras`, views that are no project. | `src/frontend/components/ui/CommandPicker.tsx:434-457` |
| [`useSendComments`](components/content/passages/useSendComments.ts.md#interface-useSendComments) | function | ×3 | ×3 | `prepare` runs first, e.g. to save the text the lines count in; `submit` answers whether the agent has the message. | `src/frontend/components/content/passages/useSendComments.ts:10-31` |
| [`useTopBarSlot`](components/ui/top-bar/TopBarSlots.tsx.md#interface-useTopBarSlot) | function | ×3 | ×10 | The element registered as the `name` slot, null while none is mounted. | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:38-40` |
| [`visualTitle`](components/content/visualFiles.ts.md#interface-visualTitle) | constant | ×3 | ×3 | The file name without the ending of a visual. | `src/frontend/components/content/visualFiles.ts:10` |
| [`AppPreviewFrame`](components/content/AppPreviewFrame.tsx.md#interface-AppPreviewFrame) | function | ×2 | ×2 |  | `src/frontend/components/content/AppPreviewFrame.tsx:6-18` |
| [`ArchitectureIcon`](components/ui/ArchitectureIcon.tsx.md#interface-ArchitectureIcon) | function | ×2 | ×2 | Icon of layered planes, drawn like lucide icons. | `src/frontend/components/ui/ArchitectureIcon.tsx:2-14` |
| [`AskCard`](components/content/passages/PassageCards.tsx.md#interface-AskCard) | function | ×2 | ×2 | Asks and shows the answer in place; another question may follow, the card stays until it is closed. | `src/frontend/components/content/passages/PassageCards.tsx:59-97` |
| [`AssistantChat`](components/content/AssistantChat.tsx.md#interface-AssistantChat) | function | ×2 | ×2 | Message list and composer. `renderActions` adds controls under finished replies, not under failed ones;… | `src/frontend/components/content/AssistantChat.tsx:139-196` |
| [`BARRIER_TOP`](components/ui/top-bar/TopBarFit.tsx.md#interface-BARRIER_TOP) | constant | ×2 | ×2 | Where a page below the bar starts, as `top-*`, `pt-*` and in px. Literals, since Tailwind cannot read computed classes. | `src/frontend/components/ui/top-bar/TopBarFit.tsx:35` |
| [`BoardColumn`](components/ui/BoardColumn.tsx.md#interface-BoardColumn) | function | ×2 | ×4 |  | `src/frontend/components/ui/BoardColumn.tsx:27-47` |
| [`ComposerEditorHandle`](components/ui/ComposerEditor.tsx.md#interface-ComposerEditorHandle) | interface | ×2 | ×2 |  | `src/frontend/components/ui/ComposerEditor.tsx:32-37` |
| [`ComposerMicButton`](components/ui/ComposerMicButton.tsx.md#interface-ComposerMicButton) | function | ×2 | ×2 | Starts and stops a dictation. The transcript streams in a panel above the nearest positioned ancestor and is appended… | `src/frontend/components/ui/ComposerMicButton.tsx:14-44` |
| [`ConnectionDrawing`](components/diagram/DiagramShapes.tsx.md#interface-ConnectionDrawing) | constant | ×2 | ×2 |  | `src/frontend/components/diagram/DiagramShapes.tsx:74-106` |
| [`ConnectionStatus`](components/ui/ConnectionStatus.tsx.md#interface-ConnectionStatus) | function | ×2 | ×2 |  | `src/frontend/components/ui/ConnectionStatus.tsx:15-24` |
| [`DataTable`](components/ui/DataTable.tsx.md#interface-DataTable) | function | ×2 | ×2 |  | `src/frontend/components/ui/DataTable.tsx:51-110` |
| [`DiagramCard`](components/diagram/DiagramCard.tsx.md#interface-DiagramCard) | function | ×2 | ×4 |  | `src/frontend/components/diagram/DiagramCard.tsx:36-55` |
| [`DiagramLine`](components/diagram/DiagramLine.tsx.md#interface-DiagramLine) | function | ×2 | ×3 |  | `src/frontend/components/diagram/DiagramLine.tsx:58-97` |
| [`DiagramSurface`](components/diagram/DiagramSurface.tsx.md#interface-DiagramSurface) | function | ×2 | ×3 | A diagram on a canvas to pan and zoom; fills its parent's box. | `src/frontend/components/diagram/DiagramSurface.tsx:65-131` |
| [`DiagramSurfaceHandle`](components/diagram/DiagramSurface.tsx.md#interface-DiagramSurfaceHandle) | interface | ×2 | ×2 |  | `src/frontend/components/diagram/DiagramSurface.tsx:21-34` |
| [`EDITOR_PAGE`](components/ui/pages.ts.md#interface-EDITOR_PAGE) | constant | ×2 | ×2 | Neovim's page, like the PDF's (`.pdf-page`). | `src/frontend/components/ui/pages.ts:4` |
| [`EditorSection`](components/ui/EditorPage.tsx.md#interface-EditorSection) | function | ×2 | ×4 |  | `src/frontend/components/ui/EditorPage.tsx:45-52` |
| [`FRAMED_PAGE`](components/ui/pages.ts.md#interface-FRAMED_PAGE) | constant | ×2 | ×3 | A page that fills a window or panel, whose frame is its card. | `src/frontend/components/ui/pages.ts:13` |
| [`FileVideo`](components/content/MissingFile.tsx.md#interface-FileVideo) | function | ×2 | ×2 |  | `src/frontend/components/content/MissingFile.tsx:51-55` |
| [`LIBRARY_CARD_CLASS`](components/ui/Library.tsx.md#interface-LIBRARY_CARD_CLASS) | constant | ×2 | ×2 | The surface of a card, for content that is no `LibraryCard`. | `src/frontend/components/ui/Library.tsx:14` |
| [`LibraryCards`](components/ui/Library.tsx.md#interface-LibraryCards) | function | ×2 | ×6 | The cards of a section, each to be given in an `&lt;li>`: one below the other when narrow, in columns when wide. | `src/frontend/components/ui/Library.tsx:63-65` |
| [`MIN_CONTENT_PX`](components/ui/center.ts.md#interface-MIN_CONTENT_PX) | constant | ×2 | ×2 | Narrowest document or canvas in the left sidebar. | `src/frontend/components/ui/center.ts:11` |
| [`MIN_PANEL_PX`](components/ui/center.ts.md#interface-MIN_PANEL_PX) | constant | ×2 | ×2 | Narrowest right panel beside the center. | `src/frontend/components/ui/center.ts:17` |
| [`MarkdownBlock`](components/content/MarkdownBlock.tsx.md#interface-MarkdownBlock) | function | ×2 | ×2 | `onOpenLine` gets the 0-based number of a clicked line that `isLineOpenable` accepts. | `src/frontend/components/content/MarkdownBlock.tsx:18-39` |
| [`Meter`](components/ui/Meter.tsx.md#interface-Meter) | function | ×2 | ×2 | Hairline bar filled to `percent`, at most to its end. | `src/frontend/components/ui/Meter.tsx:2-6` |
| [`OwnSnapContent`](components/ui/snap-view/SnapContent.tsx.md#interface-OwnSnapContent) | function | ×2 | ×6 | Content of the view `id` that the calling tab renders itself, so it keeps the tab's contexts and state wherever it… | `src/frontend/components/ui/snap-view/SnapContent.tsx:99-121` |
| [`PAGE_SIDE_GAP`](components/content/pdf/pdfLayout.ts.md#interface-PAGE_SIDE_GAP) | constant | ×2 | ×2 | Px left and right of a fitted page. | `src/frontend/components/content/pdf/pdfLayout.ts:12` |
| [`PDF_SCOPES`](components/content/pdf/pdfPassages.ts.md#interface-PDF_SCOPES) | constant | ×2 | ×2 |  | `src/frontend/components/content/pdf/pdfPassages.ts:21-30` |
| [`PUT_AWAY`](components/ui/snap-view/openViews.ts.md#interface-PUT_AWAY) | constant | ×2 | ×2 | `dockedIn` of a view that shows nowhere but keeps e.g. unsaved text: a closed one that its tab renders, or one a tool… | `src/frontend/components/ui/snap-view/openViews.ts:42` |
| [`PdfPageBox`](components/content/PdfViewer.tsx.md#interface-PdfPageBox) | type | ×2 | ×2 | Page `width`, and the space above the first page and below the last, in px. | `src/frontend/components/content/PdfViewer.tsx:24` |
| [`PdfReveal`](components/content/PdfViewer.tsx.md#interface-PdfReveal) | type | ×2 | ×2 | A spot to bring into view: the page's first text line that holds one of `words`, else `y` PDF points down from its top.… | `src/frontend/components/content/PdfViewer.tsx:27` |
| [`PdfWord`](components/content/pdf/pdfText.ts.md#interface-PdfWord) | type | ×2 | ×2 | The word at a double-clicked spot: `text` (empty when none), the clicked character's `offset` in it in code points, and… | `src/frontend/components/content/pdf/pdfText.ts:12` |
| [`PlotDraft`](components/content/PlotDraft.tsx.md#interface-PlotDraft) | function | ×2 | ×2 |  | `src/frontend/components/content/PlotDraft.tsx:6-12` |
| [`ReadPassage`](components/content/passages/Passages.tsx.md#interface-ReadPassage) | interface | ×2 | ×2 | What a surface knows about a selected range. | `src/frontend/components/content/passages/Passages.tsx:20-26` |
| [`RowAction`](components/ui/ListRow.tsx.md#interface-RowAction) | interface | ×2 | ×3 |  | `src/frontend/components/ui/ListRow.tsx:11-17` |
| [`SESSION_TEXT_WIDTH`](components/ui/SessionCard.tsx.md#interface-SESSION_TEXT_WIDTH) | constant | ×2 | ×2 |  | `src/frontend/components/ui/SessionCard.tsx:5` |
| [`SIDEBAR_DOCK`](components/ui/snap-view/openViews.ts.md#interface-SIDEBAR_DOCK) | constant | ×2 | ×2 | `dockedIn` of the view in the left sidebar. | `src/frontend/components/ui/snap-view/openViews.ts:40` |
| [`SMALL_ICON_BUTTON_CLASS`](components/ui/controlClasses.ts.md#interface-SMALL_ICON_BUTTON_CLASS) | constant | ×2 | ×3 | For an icon at the end of a menu row. | `src/frontend/components/ui/controlClasses.ts:15` |
| [`SNAP_OUT_PX`](components/ui/center.ts.md#interface-SNAP_OUT_PX) | constant | ×2 | ×3 | Pointer travel that pulls it off again: longer, so that a snap holds against a trembling hand. | `src/frontend/components/ui/center.ts:64` |
| [`SelectedPassage`](components/content/passages/Passages.tsx.md#interface-SelectedPassage) | interface | ×2 | ×3 |  | `src/frontend/components/content/passages/Passages.tsx:28` |
| [`ShapeDrawing`](components/diagram/DiagramShapes.tsx.md#interface-ShapeDrawing) | constant | ×2 | ×3 |  | `src/frontend/components/diagram/DiagramShapes.tsx:48-72` |
| [`SidebarTakeoverContent`](components/ui/SidebarTakeover.tsx.md#interface-SidebarTakeoverContent) | function | ×2 | ×4 | `children` filling the claimed sidebar under a bar with `title`, which leads back to the app's navigation. | `src/frontend/components/ui/SidebarTakeover.tsx:129-149` |
| [`SnapViewKind`](components/ui/snap-view/defineSnapView.ts.md#interface-SnapViewKind) | interface | ×2 | ×2 |  | `src/frontend/components/ui/snap-view/defineSnapView.ts:8-30` |
| [`StaticRow`](components/ui/Disclosure.tsx.md#interface-StaticRow) | function | ×2 | ×3 | A row with nothing to open: a blank where a fold-out row has its chevron. | `src/frontend/components/ui/Disclosure.tsx:47-60` |
| [`StatusCardHead`](components/ui/ListRow.tsx.md#interface-StatusCardHead) | function | ×2 | ×2 | The line at the top of a `StatusCard`. | `src/frontend/components/ui/ListRow.tsx:78-80` |
| [`TopBarExtra`](components/ui/top-bar/TopBarFit.tsx.md#interface-TopBarExtra) | function | ×2 | ×6 | Part of a control that collapses when the bar is short of room. | `src/frontend/components/ui/top-bar/TopBarFit.tsx:24-32` |
| [`TopBarPill`](components/ui/top-bar/TopBar.tsx.md#interface-TopBarPill) | function | ×2 | ×39 | A solid pill around selectors and readouts, hidden when empty. It keeps its size in a narrow bar unless it `canShrink`,… | `src/frontend/components/ui/top-bar/TopBar.tsx:207-211` |
| [`TreeMetaColumn`](components/ui/TreeGuides.tsx.md#interface-TreeMetaColumn) | interface | ×2 | ×2 | A right-aligned meta column, `chars` characters wide. | `src/frontend/components/ui/TreeGuides.tsx:117` |
| [`TreeMetaHeaders`](components/ui/TreeGuides.tsx.md#interface-TreeMetaHeaders) | function | ×2 | ×2 | The headers of the meta columns, lined up with the values below. | `src/frontend/components/ui/TreeGuides.tsx:145-147` |
| [`TreeMetaValues`](components/ui/TreeGuides.tsx.md#interface-TreeMetaValues) | function | ×2 | ×2 | A row's meta values, each in its column. | `src/frontend/components/ui/TreeGuides.tsx:140-142` |
| [`UndoRedoButtons`](components/ui/ToolbarButtons.tsx.md#interface-UndoRedoButtons) | function | ×2 | ×2 |  | `src/frontend/components/ui/ToolbarButtons.tsx:26-38` |
| [`commentsMessage`](components/content/passages/passage.ts.md#interface-commentsMessage) | function | ×2 | ×2 | `comments` as one message to an agent: each document named once, then its comments in reading order. | `src/frontend/components/content/passages/passage.ts:151-159` |
| [`diagramColor`](components/diagram/DiagramShapes.tsx.md#interface-diagramColor) | constant | ×2 | ×2 |  | `src/frontend/components/diagram/DiagramShapes.tsx:11` |
| [`elementOf`](components/content/passages/shownText.ts.md#interface-elementOf) | constant | ×2 | ×2 | `node` itself, or the element around a text. | `src/frontend/components/content/passages/shownText.ts:7` |
| [`enterMode`](components/ui/snap-view/sidebarTools.ts.md#interface-enterMode) | function | ×2 | ×2 | Open the tool in the sidebar as the mode of the tab in front, in place of the mode before. | `src/frontend/components/ui/snap-view/sidebarTools.ts:162-177` |
| [`floatOwnView`](components/ui/snap-view/openViews.ts.md#interface-floatOwnView) | function | ×2 | ×2 | Show the view that tab `owner` renders itself as a window on top. Returns its id. | `src/frontend/components/ui/snap-view/openViews.ts:149-155` |
| [`frameFontSize`](components/content/MissingFile.tsx.md#interface-frameFontSize) | function | ×2 | ×2 | The notice's `fontSize` in a frame `width` canvas units wide, readable at any zoom that shows the frame whole. | `src/frontend/components/content/MissingFile.tsx:25-27` |
| [`isDiagramPath`](components/content/visualFiles.ts.md#interface-isDiagramPath) | constant | ×2 | ×2 |  | `src/frontend/components/content/visualFiles.ts:7` |
| [`isPlotPath`](components/content/visualFiles.ts.md#interface-isPlotPath) | constant | ×2 | ×4 |  | `src/frontend/components/content/visualFiles.ts:6` |
| [`isRemoveRowKey`](components/ui/CommandPicker.tsx.md#interface-isRemoveRowKey) | function | ×2 | ×2 | A bare Delete with the search caret at its end (before that it edits the search): the key that removes the highlighted… | `src/frontend/components/ui/CommandPicker.tsx:141-145` |
| [`isSidebarTool`](components/ui/snap-view/sidebarTools.ts.md#interface-isSidebarTool) | function | ×2 | ×2 |  | `src/frontend/components/ui/snap-view/sidebarTools.ts:91-93` |
| [`leftCover`](components/ui/center.ts.md#interface-leftCover) | constant | ×2 | ×3 | The left sidebar while it holds content, else null. | `src/frontend/components/ui/center.ts:27` |
| [`neighbourKey`](components/ui/CommandPicker.tsx.md#interface-neighbourKey) | function | ×2 | ×2 | The row after `key`, for the last one the row before it: where the highlight goes once `key`'s row is removed. | `src/frontend/components/ui/CommandPicker.tsx:148-151` |
| [`nestCards`](components/diagram/nestedNodes.ts.md#interface-nestCards) | function | ×2 | ×2 | React Flow nodes for the cards, parents before their children; `contentOf` gives the rest, such as `type` and `data`. | `src/frontend/components/diagram/nestedNodes.ts:30-47` |
| [`openSidebarTool`](components/ui/snap-view/sidebarTools.ts.md#interface-openSidebarTool) | function | ×2 | ×2 | Show the tool at `path`: in its window when it has one, else as the mode of the tab in front, for the project… | `src/frontend/components/ui/snap-view/sidebarTools.ts:262-267` |
| [`ownedViewId`](components/ui/snap-view/openViews.ts.md#interface-ownedViewId) | function | ×2 | ×2 | Id of the view of `kind` that tab `owner` renders itself, open or not. | `src/frontend/components/ui/snap-view/openViews.ts:144-146` |
| [`passageText`](components/content/passages/passageText.ts.md#interface-passageText) | function | ×2 | ×2 | The Markdown of `range`, the current selection, null when it reaches out of `container`. | `src/frontend/components/content/passages/passageText.ts:20-30` |
| [`readPdfPassage`](components/content/pdf/pdfPassages.ts.md#interface-readPdfPassage) | function | ×2 | ×2 | The selected text when it lies on one page. | `src/frontend/components/content/pdf/pdfPassages.ts:33-38` |
| [`returnView`](components/ui/snap-view/openViews.ts.md#interface-returnView) | function | ×2 | ×3 | Give the view back to the tab that owns it, which shows it in full again. | `src/frontend/components/ui/snap-view/openViews.ts:268-270` |
| [`roundedPageClip`](components/ui/top-bar/TopBarFit.tsx.md#interface-roundedPageClip) | function | ×2 | ×2 | `clip-path` that cuts a box to a centered `width` (CSS length) with rounded corners. | `src/frontend/components/ui/top-bar/TopBarFit.tsx:43-46` |
| [`showInSidebar`](components/ui/snap-view/sidebarTools.ts.md#interface-showInSidebar) | function | ×2 | ×3 | `dockInSidebar`, with the sidebar open and nothing over it. | `src/frontend/components/ui/snap-view/sidebarTools.ts:142-146` |
| [`surfaceClass`](components/ui/PillPopover.tsx.md#interface-surfaceClass) | constant | ×2 | ×2 | Raised card look shared by the panel and anything shown beside it. | `src/frontend/components/ui/PillPopover.tsx:16` |
| [`toolButton`](components/ui/ToolbarButtons.tsx.md#interface-toolButton) | constant | ×2 | ×2 |  | `src/frontend/components/ui/ToolbarButtons.tsx:10` |
| [`useAltKeyPicker`](components/ui/CommandPicker.tsx.md#interface-useAltKeyPicker) | function | ×2 | ×2 | Open state of a `FloatingPicker` that Alt+`key` toggles in the active tab, except from a terminal. Another tab coming… | `src/frontend/components/ui/CommandPicker.tsx:463-476` |
| [`useAssistantChat`](components/content/AssistantChat.tsx.md#interface-useAssistantChat) | function | ×2 | ×2 | A chat whose whole history and `systemPrompt` go with every turn; nothing is stored. | `src/frontend/components/content/AssistantChat.tsx:70-96` |
| [`useComments`](components/content/passages/commentStore.ts.md#interface-useComments) | function | ×2 | ×2 |  | `src/frontend/components/content/passages/commentStore.ts:124-126` |
| [`useConnectionLines`](components/diagram/DiagramShapes.tsx.md#interface-useConnectionLines) | function | ×2 | ×2 |  | `src/frontend/components/diagram/DiagramShapes.tsx:25-30` |
| [`useDiagramTextMeasure`](components/diagram/DiagramShapes.tsx.md#interface-useDiagramTextMeasure) | function | ×2 | ×2 | Measures text in the look's font, anew once the fonts have loaded. | `src/frontend/components/diagram/DiagramShapes.tsx:14-23` |
| [`useHasTopBarSlot`](components/ui/top-bar/TopBarSlots.tsx.md#interface-useHasTopBarSlot) | function | ×2 | ×2 | Whether every one of `names` has a mounted slot. | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:43-46` |
| [`useInlineRename`](components/ui/file-tree/useInlineRename.ts.md#interface-useInlineRename) | function | ×2 | ×2 | Renames one row at a time: `renameOf` gives the row with a unique `key` its `rename`, `start` begins with the row of… | `src/frontend/components/ui/file-tree/useInlineRename.ts:17-27` |
| [`useMenuPopover`](components/ui/MenuPopover.tsx.md#interface-useMenuPopover) | function | ×2 | ×2 | Open state of a trigger and its menu, closed by a press outside `ref` and, with `escape`, by Escape. | `src/frontend/components/ui/MenuPopover.tsx:30-38` |
| [`useOneShotStream`](components/content/AssistantChat.tsx.md#interface-useOneShotStream) | function | ×2 | ×2 | One streamed reply to a single question; when it fails, `text` keeps what arrived. | `src/frontend/components/content/AssistantChat.tsx:99-116` |
| [`useOpenItem`](components/ui/snap-view/SnapContent.tsx.md#interface-useOpenItem) | function | ×2 | ×2 | Shows an item in the tabs, for the content of a view. | `src/frontend/components/ui/snap-view/SnapContent.tsx:153-155` |
| [`usePathTree`](components/ui/file-tree/useFileTree.ts.md#interface-usePathTree) | function | ×2 | ×2 | Open folders by path: all start collapsed, and collapsing one collapses what lies in it. With `storageKey` they are… | `src/frontend/components/ui/file-tree/useFileTree.ts:62-82` |
| [`useSidebarTakeover`](components/ui/SidebarTakeover.tsx.md#interface-useSidebarTakeover) | function | ×2 | ×2 | Claims the sidebar while `view` is on screen and `isInFront`; null where the app has none. With `onClose` (keep it… | `src/frontend/components/ui/SidebarTakeover.tsx:77-104` |
| [`useSidebarView`](components/ui/snap-view/SidebarView.tsx.md#interface-useSidebarView) | function | ×2 | ×2 | The view docked in the left sidebar, null without one. | `src/frontend/components/ui/snap-view/SidebarView.tsx:22-24` |
| [`withBlockBelow`](components/content/markdown/insertBlock.ts.md#interface-withBlockBelow) | function | ×2 | ×2 | `source` with `block` below the line of `cursor`, or at the end without one and while it is in the YAML header, which… | `src/frontend/components/content/markdown/insertBlock.ts:6-11` |
| [`BARLESS_CLASS`](components/ui/center.ts.md#interface-BARLESS_CLASS) | constant | ×1 | ×2 | Hides a bar of such a view. Touch keeps it: it has no key to close the view with. | `src/frontend/components/ui/center.ts:47` |
| [`BARRIER_PAD`](components/ui/top-bar/TopBarFit.tsx.md#interface-BARRIER_PAD) | constant | ×1 | ×2 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:36` |
| [`BarButton`](components/ui/snap-view/SnapBar.tsx.md#interface-BarButton) | function | ×1 | ×1 |  | `src/frontend/components/ui/snap-view/SnapBar.tsx:11-17` |
| [`CENTER_SURFACE_CLASS`](components/ui/CenterCard.tsx.md#interface-CENTER_SURFACE_CLASS) | constant | ×1 | ×1 | For the surface a card may cover, the card directly follows it. | `src/frontend/components/ui/CenterCard.tsx:11` |
| [`COMPOSER_CARD_CLASS`](components/ui/Composer.tsx.md#interface-COMPOSER_CARD_CLASS) | constant | ×1 | ×1 |  | `src/frontend/components/ui/Composer.tsx:16` |
| [`COMPOSER_ICON_BUTTON`](components/ui/ComposerMicButton.tsx.md#interface-COMPOSER_ICON_BUTTON) | re-export | ×1 | ×1 | from src/frontend/components/ui/ComposerMicButton.tsx | `src/frontend/components/ui/Composer.tsx:10` |
| [`COVERS_CENTER_CLASS`](components/ui/CenterCard.tsx.md#interface-COVERS_CENTER_CLASS) | constant | ×1 | ×1 | Hides the surface before it. | `src/frontend/components/ui/CenterCard.tsx:13` |
| [`CardMeta`](components/ui/ContainerCard.tsx.md#interface-CardMeta) | function | ×1 | ×1 | Renders nothing without a stage and a trailing text. | `src/frontend/components/ui/ContainerCard.tsx:10-23` |
| [`CenterCard`](components/ui/CenterCard.tsx.md#interface-CenterCard) | function | ×1 | ×2 | `children` over the surface before it, a sibling with `CENTER_SURFACE_CLASS`. Unmount it on `onShut`, not when it… | `src/frontend/components/ui/CenterCard.tsx:32-65` |
| [`Composer`](components/ui/Composer.tsx.md#interface-Composer) | function | ×1 | ×2 | The whole card. Enter submits while sending is possible, Shift+Enter breaks the line. | `src/frontend/components/ui/Composer.tsx:27-75` |
| [`ComposerEditor`](components/ui/ComposerEditor.tsx.md#interface-ComposerEditor) | constant | ×1 | ×1 | A markdown editor for a composer's draft that grows with its text. Changed props keep caret and undo history. | `src/frontend/components/ui/ComposerEditor.tsx:62-147` |
| [`ComposerSendButton`](components/ui/Composer.tsx.md#interface-ComposerSendButton) | function | ×1 | ×1 | Stop while streaming, a spinner while `busy`, else send, which a press reaches only when `ready`. `hasFollowUp` names… | `src/frontend/components/ui/Composer.tsx:78-98` |
| [`Container`](components/ui/ContainerCard.tsx.md#interface-Container) | function | ×1 | ×4 | A card whose title row opens and closes its content; the meta line always shows. | `src/frontend/components/ui/ContainerCard.tsx:26-50` |
| [`DEFAULT_DRAG_KIND`](components/ui/file-tree/FileTree.tsx.md#interface-DEFAULT_DRAG_KIND) | constant | ×1 | ×1 |  | `src/frontend/components/ui/file-tree/FileTree.tsx:123` |
| [`DataTableColumn`](components/ui/DataTable.tsx.md#interface-DataTableColumn) | interface | ×1 | ×2 | Plugins written by users pass these props and columns: add, never rename | `src/frontend/components/ui/DataTable.tsx:11-17` |
| [`DiagramConnection`](components/diagram/useConnectionRoutes.ts.md#interface-DiagramConnection) | interface | ×1 | ×3 |  | `src/frontend/components/diagram/useConnectionRoutes.ts:11-17` |
| [`DiagramDetail`](components/diagram/useDiagramDetail.ts.md#interface-DiagramDetail) | type | ×1 | ×3 | - `full`: text at its normal size is readable | `src/frontend/components/diagram/useDiagramDetail.ts:9` |
| [`DiagramDetails`](components/diagram/DiagramDetails.tsx.md#interface-DiagramDetails) | function | ×1 | ×2 | Lays a diagram out with the details of what is selected; fills its parent's box. | `src/frontend/components/diagram/DiagramDetails.tsx:72-118` |
| [`DrawnPaths`](components/diagram/DiagramShapes.tsx.md#interface-DrawnPaths) | function | ×1 | ×1 |  | `src/frontend/components/diagram/DiagramShapes.tsx:32-46` |
| [`EDITOR_INPUT_CLASS`](components/ui/EditorPage.tsx.md#interface-EDITOR_INPUT_CLASS) | constant | ×1 | ×4 |  | `src/frontend/components/ui/EditorPage.tsx:9` |
| [`EDITOR_TITLE_CLASS`](components/ui/EditorPage.tsx.md#interface-EDITOR_TITLE_CLASS) | constant | ×1 | ×1 |  | `src/frontend/components/ui/EditorPage.tsx:10` |
| [`FALLBACK_SIZE`](components/diagram/nestedNodes.ts.md#interface-FALLBACK_SIZE) | constant | ×1 | ×1 | The size of a card not measured yet. | `src/frontend/components/diagram/nestedNodes.ts:7` |
| [`FRAME_RADIUS_PX`](components/ui/snap-view/frame.ts.md#interface-FRAME_RADIUS_PX) | constant | ×1 | ×1 |  | `src/frontend/components/ui/snap-view/frame.ts:4` |
| [`FRAME_RESIZE_TICKS`](components/ui/snap-view/frame.ts.md#interface-FRAME_RESIZE_TICKS) | constant | ×1 | ×1 | SVG path of the resize ticks, in a 16 px box at the bottom right. | `src/frontend/components/ui/snap-view/frame.ts:3` |
| [`FileTreeCreateChoice`](components/ui/file-tree/FileTree.tsx.md#interface-FileTreeCreateChoice) | interface | ×1 | ×1 | A second input of a create form, e.g. the branch a new worktree starts from. | `src/frontend/components/ui/file-tree/FileTree.tsx:25-35` |
| [`FindBar`](components/ui/FindBar.tsx.md#interface-FindBar) | function | ×1 | ×1 | Mount once per page. Enter and Shift+Enter step through the hits, a press elsewhere or Ctrl/Cmd+arrow changes the area,… | `src/frontend/components/ui/FindBar.tsx:55-411` |
| [`InSnapBar`](components/ui/snap-view/SnapContent.tsx.md#interface-InSnapBar) | function | ×1 | ×2 | Renders `children` into the bar of the frame view `id` lies in, nothing while it has none. | `src/frontend/components/ui/snap-view/SnapContent.tsx:141-144` |
| [`LazyPdfPages`](components/content/LazyPdfViewer.tsx.md#interface-LazyPdfPages) | constant | ×1 | ×1 |  | `src/frontend/components/content/LazyPdfViewer.tsx:28-31` |
| [`Ledge`](components/ui/snap-view/Ledge.tsx.md#interface-Ledge) | function | ×1 | ×1 | Its host is positioned and as wide as the view. | `src/frontend/components/ui/snap-view/Ledge.tsx:26-71` |
| [`ListRowProps`](components/ui/ListRow.tsx.md#interface-ListRowProps) | interface | ×1 | ×1 |  | `src/frontend/components/ui/ListRow.tsx:19-38` |
| [`MAX_ZOOM`](components/diagram/useSurfaceCamera.ts.md#interface-MAX_ZOOM) | constant | ×1 | ×2 |  | `src/frontend/components/diagram/useSurfaceCamera.ts:18` |
| [`MIN_ZOOM`](components/diagram/useSurfaceCamera.ts.md#interface-MIN_ZOOM) | constant | ×1 | ×2 | The zoom range at a host scale of 1. | `src/frontend/components/diagram/useSurfaceCamera.ts:17` |
| [`ModeKeys`](components/ui/snap-view/ModeKeys.tsx.md#interface-ModeKeys) | function | ×1 | ×1 | `repoInFront` names the checkout of the project in front when no session tells it. | `src/frontend/components/ui/snap-view/ModeKeys.tsx:37-73` |
| [`NOTEBOOK_PAGE`](components/ui/pages.ts.md#interface-NOTEBOOK_PAGE) | constant | ×1 | ×1 | The notebook's page: Neovim's, its cells scroll inside it. | `src/frontend/components/ui/pages.ts:10` |
| [`NO_TOP_BAR_FIT`](components/ui/top-bar/TopBarFit.tsx.md#interface-NO_TOP_BAR_FIT) | constant | ×1 | ×1 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:14` |
| [`NestableCard`](components/diagram/nestedNodes.ts.md#interface-NestableCard) | interface | ×1 | ×2 |  | `src/frontend/components/diagram/nestedNodes.ts:9-17` |
| [`OVER_CENTER_CLASS`](components/ui/CenterCard.tsx.md#interface-OVER_CENTER_CLASS) | constant | ×1 | ×1 |  | `src/frontend/components/ui/CenterCard.tsx:14` |
| [`OpenItemProvider`](components/ui/snap-view/SnapContent.tsx.md#interface-OpenItemProvider) | constant | ×1 | ×2 | Lets `useOpenItem` work in the tabs and the app's sidebar. | `src/frontend/components/ui/snap-view/SnapContent.tsx:150` |
| [`Outline`](components/content/markdown/Outline.tsx.md#interface-Outline) | function | ×1 | ×1 |  | `src/frontend/components/content/markdown/Outline.tsx:28-55` |
| [`PAGE_CLASS`](components/ui/top-bar/TopBarFit.tsx.md#interface-PAGE_CLASS) | constant | ×1 | ×1 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:40` |
| [`PAGE_GAP`](components/content/pdf/pdfLayout.ts.md#interface-PAGE_GAP) | constant | ×1 | ×1 | Px between two pages. | `src/frontend/components/content/pdf/pdfLayout.ts:10` |
| [`PAGE_GUTTER`](components/ui/top-bar/TopBarFit.tsx.md#interface-PAGE_GUTTER) | constant | ×1 | ×1 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:38` |
| [`PDF_OPTIONS`](components/content/pdf/pdfjsWorker.ts.md#interface-PDF_OPTIONS) | constant | ×1 | ×1 | `options` of every react-pdf `Document`: one object, since a changed identity reloads the document. | `src/frontend/components/content/pdf/pdfjsWorker.ts:9` |
| [`PICKER_PANEL_RADIUS_PX`](components/ui/CommandPicker.tsx.md#interface-PICKER_PANEL_RADIUS_PX) | constant | ×1 | ×1 | Corner radius of the preview window. | `src/frontend/components/ui/CommandPicker.tsx:27` |
| [`PREVIEW_PAGE`](components/ui/pages.ts.md#interface-PREVIEW_PAGE) | constant | ×1 | ×1 | The rendered Markdown's page. | `src/frontend/components/ui/pages.ts:7` |
| [`PassageActions`](components/content/passages/PassageActions.tsx.md#interface-PassageActions) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/PassageActions.tsx:20-34` |
| [`PdfViewer`](components/content/PdfViewer.tsx.md#interface-PdfViewer) | function | ×1 | ×2 | Shows a PDF's pages in a scroller with zoom controls. A new `url` starts over, unless `documentKey` stays the same. | `src/frontend/components/content/PdfViewer.tsx:47-419` |
| [`PickerRowState`](components/ui/CommandPicker.tsx.md#interface-PickerRowState) | type | ×1 | ×1 | Whether a picker shows every row of its query. After a failed search it may still show rows found without it. | `src/frontend/components/ui/CommandPicker.tsx:33` |
| [`PreviewControls`](components/ui/CommandPicker.tsx.md#interface-PreviewControls) | function | ×1 | ×2 | The clickable part of a picker's preview: a press on it keeps the picker open and its search focused. | `src/frontend/components/ui/CommandPicker.tsx:194-197` |
| [`ReplacedTexts`](components/ui/ReplacedTexts.tsx.md#interface-ReplacedTexts) | function | ×1 | ×1 | All open messages, rendered once for the whole app. | `src/frontend/components/ui/ReplacedTexts.tsx:52-60` |
| [`ResizeEdges`](components/ui/columnResize.tsx.md#interface-ResizeEdges) | function | ×1 | ×1 | Drag strips on the side edges of the closest `relative` element, none without `onResizeStart`. | `src/frontend/components/ui/columnResize.tsx:46-56` |
| [`ResizeStart`](components/ui/columnResize.tsx.md#interface-ResizeStart) | type | ×1 | ×1 |  | `src/frontend/components/ui/columnResize.tsx:12` |
| [`SaveAsModal`](components/ui/SaveAsModal.tsx.md#interface-SaveAsModal) | function | ×1 | ×1 |  | `src/frontend/components/ui/SaveAsModal.tsx:22-53` |
| [`SendStopButton`](components/content/AssistantChat.tsx.md#interface-SendStopButton) | function | ×1 | ×1 |  | `src/frontend/components/content/AssistantChat.tsx:118-136` |
| [`SidebarHead`](components/ui/snap-view/SidebarView.tsx.md#interface-SidebarHead) | function | ×1 | ×1 | The sidebar's top row. Dragging it takes a docked tool out. | `src/frontend/components/ui/snap-view/SidebarView.tsx:27-49` |
| [`SidebarTakeoverSlot`](components/ui/SidebarTakeover.tsx.md#interface-SidebarTakeoverSlot) | function | ×1 | ×1 |  | `src/frontend/components/ui/SidebarTakeover.tsx:119-126` |
| [`SidebarView`](components/ui/snap-view/SidebarView.tsx.md#interface-SidebarView) | function | ×1 | ×1 | `view` filling the left sidebar: one with a ledge has just that, any other that is no tool a bar with a button for… | `src/frontend/components/ui/snap-view/SidebarView.tsx:52-82` |
| [`SnapContentLayer`](components/ui/snap-view/SnapContent.tsx.md#interface-SnapContentLayer) | function | ×1 | ×1 | The content of every open view, and of a closed stage until it slid away. Render it once, inside the providers the… | `src/frontend/components/ui/snap-view/SnapContent.tsx:158-169` |
| [`SnapControls`](components/ui/snap-view/SnapContent.tsx.md#interface-SnapControls) | function | ×1 | ×1 | Where a frame's bar shows the controls of view `id`. | `src/frontend/components/ui/snap-view/SnapContent.tsx:126-138` |
| [`SnapParams`](components/ui/snap-view/openViews.ts.md#interface-SnapParams) | interface | ×1 | ×2 | What a view shows; one kind shows the same `path` of the same project only once. | `src/frontend/components/ui/snap-view/openViews.ts:10-17` |
| [`SnapWindows`](components/ui/snap-view/SnapWindows.tsx.md#interface-SnapWindows) | function | ×1 | ×1 | Every floating view. `activeTabId` is the tab whose side panel takes a dropped one, `onDocked` hears of a view docked… | `src/frontend/components/ui/snap-view/SnapWindows.tsx:201-242` |
| [`Stage`](components/ui/snap-view/Stage.tsx.md#interface-Stage) | function | ×1 | ×2 | `children` with the enclosing tab's stage over them. The box around needs a position. | `src/frontend/components/ui/snap-view/Stage.tsx:32-48` |
| [`StatusCard`](components/ui/ListRow.tsx.md#interface-StatusCard) | function | ×1 | ×4 | The card around a `StatusCardHead` and what belongs below it. | `src/frontend/components/ui/ListRow.tsx:73-75` |
| [`SubmitKey`](components/ui/ComposerEditor.tsx.md#interface-SubmitKey) | type | ×1 | ×2 | The key that submitted the draft. | `src/frontend/components/ui/ComposerEditor.tsx:40` |
| [`TREE_META_TEXT`](components/ui/TreeGuides.tsx.md#interface-TREE_META_TEXT) | constant | ×1 | ×1 |  | `src/frontend/components/ui/TreeGuides.tsx:25` |
| [`TabView`](components/ui/snap-view/TabView.tsx.md#interface-TabView) | function | ×1 | ×1 |  | `src/frontend/components/ui/snap-view/TabView.tsx:33-38` |
| [`TopBar`](components/ui/top-bar/TopBar.tsx.md#interface-TopBar) | function | ×1 | ×1 | A toolbar floating over the workspace, whose content scrolls on underneath. Every control lies in a `TopBarPill` or a… | `src/frontend/components/ui/top-bar/TopBar.tsx:178-204` |
| [`TopBarFit`](components/ui/top-bar/TopBarFit.tsx.md#interface-TopBarFit) | interface | ×1 | ×1 | What of a bar would cover the chat column under it. | `src/frontend/components/ui/top-bar/TopBarFit.tsx:12` |
| [`TopBarFitContext`](components/ui/top-bar/TopBarFit.tsx.md#interface-TopBarFitContext) | constant | ×1 | ×2 | The surrounding bar's fit; null outside a bar, where controls stay expanded. | `src/frontend/components/ui/top-bar/TopBarFit.tsx:17` |
| [`TopBarTransparent`](components/ui/top-bar/TopBar.tsx.md#interface-TopBarTransparent) | function | ×1 | ×11 | Holds icon buttons without a backing, hidden when empty. With `fitIgnore` an adaptive bar does not count its room, for… | `src/frontend/components/ui/top-bar/TopBar.tsx:214-216` |
| [`TreeActionButton`](components/ui/file-tree/FileTree.tsx.md#interface-TreeActionButton) | function | ×1 | ×4 | A row's small icon button. | `src/frontend/components/ui/file-tree/FileTree.tsx:144-155` |
| [`WindowHeader`](components/ui/FloatingWindow.tsx.md#interface-WindowHeader) | function | ×1 | ×1 | The header of a floating window, for content that decides itself what it shows. Outside a window it has no close button. | `src/frontend/components/ui/FloatingWindow.tsx:68-70` |
| [`WorktreesIcon`](components/ui/WorktreesIcon.tsx.md#interface-WorktreesIcon) | function | ×1 | ×1 | Icon of one node branching into three, drawn like lucide icons. | `src/frontend/components/ui/WorktreesIcon.tsx:2-16` |
| [`anchorOfLines`](components/content/passages/passage.ts.md#interface-anchorOfLines) | function | ×1 | ×1 | The whole lines `start` to `end` of `text`, null when it has none such or they are blank. | `src/frontend/components/content/passages/passage.ts:94-101` |
| [`blocksShownBy`](components/content/markdown/sourceBlocks.ts.md#interface-blocksShownBy) | function | ×1 | ×1 | The blocks of `source`, or null when they are not one to one what `elements` show. | `src/frontend/components/content/markdown/sourceBlocks.ts:54-59` |
| [`centerCardClass`](components/ui/CenterCard.tsx.md#interface-centerCardClass) | function | ×1 | ×1 | Place of a card that is or was over the center, and what it does to the surface beneath. | `src/frontend/components/ui/CenterCard.tsx:17-21` |
| [`clearComments`](components/content/passages/commentStore.ts.md#interface-clearComments) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/commentStore.ts:78-80` |
| [`closePagesOverCompanion`](components/ui/snap-view/sidebarTools.ts.md#interface-closePagesOverCompanion) | function | ×1 | ×1 | Close what was opened from the mode over its companion. Tells whether there was anything. | `src/frontend/components/ui/snap-view/sidebarTools.ts:189-199` |
| [`closeViewsOfTab`](components/ui/snap-view/openViews.ts.md#interface-closeViewsOfTab) | function | ×1 | ×1 | For a tab the user closes: closes the views docked in it and its own one. | `src/frontend/components/ui/snap-view/openViews.ts:285-288` |
| [`dockView`](components/ui/snap-view/openViews.ts.md#interface-dockView) | function | ×1 | ×1 | Show the open view in front in the side panel of tab `dock`, or in the left sidebar (`SIDEBAR_DOCK`), whose view before… | `src/frontend/components/ui/snap-view/openViews.ts:171-177` |
| [`findView`](components/ui/snap-view/openViews.ts.md#interface-findView) | function | ×1 | ×1 | The open view of `kind` that shows `params`. | `src/frontend/components/ui/snap-view/openViews.ts:114-116` |
| [`floatView`](components/ui/snap-view/openViews.ts.md#interface-floatView) | function | ×1 | ×2 | Show the open view as a window on top, at `rect` or its last place. Returns its id. | `src/frontend/components/ui/snap-view/openViews.ts:165-168` |
| [`followAnchorLink`](components/content/markdown/anchors.ts.md#interface-followAnchorLink) | function | ×1 | ×1 | Click handler of a root: jumps to what the clicked link names inside it, false when it names nothing there. | `src/frontend/components/content/markdown/anchors.ts:53-61` |
| [`holdsWordsOf`](components/content/passages/passage.ts.md#interface-holdsWordsOf) | function | ×1 | ×1 | Whether `source` can be what `shown` was made from, judged by the words they share. False with too few words to tell by. | `src/frontend/components/content/passages/passage.ts:108-113` |
| [`isCoveredInSidebar`](components/ui/snap-view/openViews.ts.md#interface-isCoveredInSidebar) | function | ×1 | ×1 | Whether a tool took the view's place in the left sidebar. | `src/frontend/components/ui/snap-view/openViews.ts:57-59` |
| [`isGliding`](components/ui/center.ts.md#interface-isGliding) | constant | ×1 | ×2 | While parts glide to new places the sidebars take their widths at once: easing too, they would move the places the… | `src/frontend/components/ui/center.ts:74` |
| [`isInWindow`](components/ui/snap-view/ModeKeys.tsx.md#interface-isInWindow) | function | ×1 | ×1 | Whether `target` lies in a floating window, whose Escape is its own. | `src/frontend/components/ui/snap-view/ModeKeys.tsx:17-21` |
| [`isModeOpen`](components/ui/snap-view/sidebarTools.ts.md#interface-isModeOpen) | constant | ×1 | ×1 |  | `src/frontend/components/ui/snap-view/sidebarTools.ts:186` |
| [`lastModeRepo`](components/ui/snap-view/sidebarTools.ts.md#interface-lastModeRepo) | constant | ×1 | ×1 | The checkout a mode was last opened for, null before the first. | `src/frontend/components/ui/snap-view/sidebarTools.ts:79` |
| [`leaveMode`](components/ui/snap-view/sidebarTools.ts.md#interface-leaveMode) | function | ×1 | ×3 | Close the mode of the tab in front with all it opened, and put the sidebar back. Tells whether there was one. | `src/frontend/components/ui/snap-view/sidebarTools.ts:202-211` |
| [`linesOf`](components/content/passages/passage.ts.md#interface-linesOf) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/passage.ts:115-119` |
| [`locate`](components/content/passages/passage.ts.md#interface-locate) | function | ×1 | ×1 | Where `text`, whose hash is `currentHash`, holds the passage now, null when it is gone or no single place fits best. | `src/frontend/components/content/passages/passage.ts:75-91` |
| [`modeRepo`](components/ui/snap-view/sidebarTools.ts.md#interface-modeRepo) | constant | ×1 | ×2 | `useModeRepo` outside of rendering. | `src/frontend/components/ui/snap-view/sidebarTools.ts:76` |
| [`moveComments`](components/content/passages/commentStore.ts.md#interface-moveComments) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/commentStore.ts:82-87` |
| [`offerLostText`](components/ui/ReplacedTexts.tsx.md#interface-offerLostText) | function | ×1 | ×2 | Tell the user why the file at `path` lacks their `text`. A blank `text` shows the message alone. | `src/frontend/components/ui/ReplacedTexts.tsx:26-28` |
| [`offerReplacedText`](components/ui/ReplacedTexts.tsx.md#interface-offerReplacedText) | function | ×1 | ×2 | Show what of `mine` the text `theirs` replaced in the file at `path`. False when that is no text, e.g. for removed… | `src/frontend/components/ui/ReplacedTexts.tsx:42-47` |
| [`openView`](components/ui/snap-view/openViews.ts.md#interface-openView) | function | ×1 | ×1 | Show a view of `kind` as a window on top, wherever it was open before; `rect` places it. An open one takes over the… | `src/frontend/components/ui/snap-view/openViews.ts:131-141` |
| [`pdfSpotsOf`](components/content/pdf/pdfPassages.ts.md#interface-pdfSpotsOf) | function | ×1 | ×1 | The first and the last word of `range`, none when it lies outside the pages. | `src/frontend/components/content/pdf/pdfPassages.ts:52-60` |
| [`preloadPdfViewer`](components/content/LazyPdfViewer.tsx.md#interface-preloadPdfViewer) | function | ×1 | ×1 | Loads the viewer's code and fills the HTTP cache with pdf.js's worker. What fails here is loaded again by the viewer. | `src/frontend/components/content/LazyPdfViewer.tsx:22-26` |
| [`readPageAspects`](components/content/pdf/pdfLayout.ts.md#interface-readPageAspects) | function | ×1 | ×1 | Every page's height / width, `fallback` for pages that fail to load. | `src/frontend/components/content/pdf/pdfLayout.ts:35-37` |
| [`reconcile`](components/diagram/nestedNodes.ts.md#interface-reconcile) | function | ×1 | ×2 | The `next` items with the selection, measurements and drags of the `current` ones; an item being dragged stays as it is. | `src/frontend/components/diagram/nestedNodes.ts:75-86` |
| [`relocateComments`](components/content/passages/commentStore.ts.md#interface-relocateComments) | function | ×1 | ×2 | Lets waiting comments follow their files: `relocated` answers a path's new one, or the same path. | `src/frontend/components/content/passages/commentStore.ts:105-117` |
| [`relocateViewProject`](components/ui/snap-view/openViews.ts.md#interface-relocateViewProject) | function | ×1 | ×1 | Point the views of project `oldSlug` at `newSlug`, also where the slug is part of the path. | `src/frontend/components/ui/snap-view/openViews.ts:291-297` |
| [`returnClosedView`](components/ui/snap-view/openViews.ts.md#interface-returnClosedView) | function | ×1 | ×2 | Give tab `owner` its own view back when that was closed; one still in a window or panel stays there. | `src/frontend/components/ui/snap-view/openViews.ts:273-276` |
| [`returnToDefaultView`](components/ui/snap-view/sidebarTools.ts.md#interface-returnToDefaultView) | function | ×1 | ×1 | After the last thing over the tab's chat closed: put the side panel away, its tabs stay. With a view left in the… | `src/frontend/components/ui/snap-view/sidebarTools.ts:238-241` |
| [`selectionToMarkdown`](components/content/markdown/selectionToMarkdown.ts.md#interface-selectionToMarkdown) | function | ×1 | ×1 | Markdown for the current selection inside `root`, or null when nothing is selected. | `src/frontend/components/content/markdown/selectionToMarkdown.ts:136-145` |
| [`showStage`](components/ui/snap-view/content.ts.md#interface-showStage) | function | ×1 | ×3 | Show `path` of `kind` in the middle of the tab in front, over its chat, or as a window without a tab. | `src/frontend/components/ui/snap-view/content.ts:22-26` |
| [`sidebarContentWidth`](components/ui/center.ts.md#interface-sidebarContentWidth) | function | ×1 | ×1 | Width of content in the left sidebar: `share` of both, within what fits beside the center. | `src/frontend/components/ui/center.ts:13-15` |
| [`sidebarToolKinds`](components/ui/snap-view/defineSnapView.ts.md#interface-sidebarToolKinds) | function | ×1 | ×1 | The kinds with a `sidebarTool`, in the order of their buttons. | `src/frontend/components/ui/snap-view/defineSnapView.ts:68-70` |
| [`sourcePlaceOf`](components/content/passages/sourceLines.ts.md#interface-sourcePlaceOf) | function | ×1 | ×1 | Where `source` holds the text of `range`, null when the rendered blocks cannot be matched to it. A passage not found… | `src/frontend/components/content/passages/sourceLines.ts:32-50` |
| [`stepOutOfMode`](components/ui/snap-view/sidebarTools.ts.md#interface-stepOutOfMode) | function | ×1 | ×1 | Close the innermost thing over the tab's chat: pages beside a stage, what covers the chat, the pages of its mode, then… | `src/frontend/components/ui/snap-view/sidebarTools.ts:233-235` |
| [`stepOutOfTab`](components/ui/snap-view/content.ts.md#interface-stepOutOfTab) | constant | ×1 | ×2 | One step out of what the tab in front shows, null when it shows its chat alone. Escape takes it once no mode is open. | `src/frontend/components/ui/snap-view/content.ts:14` |
| [`stretched`](components/ui/center.ts.md#interface-stretched) | function | ×1 | ×2 | How far the rubber band gives way to a pull: easily at first, then ever less. | `src/frontend/components/ui/center.ts:69-71` |
| [`takeComments`](components/content/passages/commentStore.ts.md#interface-takeComments) | function | ×1 | ×1 | Takes every comment of `recipient`; `restore` puts them back before those written since. | `src/frontend/components/content/passages/commentStore.ts:65-69` |
| [`uncoverCenter`](components/ui/center.ts.md#interface-uncoverCenter) | function | ×1 | ×1 | Bring the center back into view, with `isCenteredKept` not from under a centered tab. Tells whether it was covered. | `src/frontend/components/ui/center.ts:50-56` |
| [`uncoverTab`](components/ui/snap-view/sidebarTools.ts.md#interface-uncoverTab) | constant | ×1 | ×1 | Close what covers the whole tab in front. Tells whether there was anything. | `src/frontend/components/ui/snap-view/sidebarTools.ts:230` |
| [`updateComment`](components/content/passages/commentStore.ts.md#interface-updateComment) | function | ×1 | ×2 |  | `src/frontend/components/content/passages/commentStore.ts:50-52` |
| [`useColumnWidth`](components/ui/columnResize.tsx.md#interface-useColumnWidth) | function | ×1 | ×1 | The width shared by every `[data-chat-column]` box, at most that of its parent. `startResize` goes on an edge's… | `src/frontend/components/ui/columnResize.tsx:18-43` |
| [`useConnectionRoutes`](components/diagram/useConnectionRoutes.ts.md#interface-useConnectionRoutes) | function | ×1 | ×1 | Where the connections between the live flow nodes run; `nodes` has parents before their children. Until a new route… | `src/frontend/components/diagram/useConnectionRoutes.ts:208-232` |
| [`useFrameRoutes`](components/diagram/useConnectionRoutes.ts.md#interface-useFrameRoutes) | function | ×1 | ×1 | Routes for connections from left to right between cards of the same frame, by connection id in absolute coordinates. | `src/frontend/components/diagram/useConnectionRoutes.ts:301-334` |
| [`useFrontContent`](components/ui/snap-view/content.ts.md#interface-useFrontContent) | function | ×1 | ×1 | The view of one of `kinds` that came to the front last, one on screen before a covered one; null without any. | `src/frontend/components/ui/snap-view/content.ts:38-45` |
| [`useIsInSidebar`](components/ui/snap-view/sidebarTools.ts.md#interface-useIsInSidebar) | function | ×1 | ×1 |  | `src/frontend/components/ui/snap-view/sidebarTools.ts:95-97` |
| [`useLaidOver`](components/ui/CenterCard.tsx.md#interface-useLaidOver) | function | ×1 | ×1 | Whether a card lies over the center: until it slid off, so that the surface beneath is not laid out anew on the way.… | `src/frontend/components/ui/CenterCard.tsx:24-29` |
| [`useModeRepo`](components/ui/snap-view/sidebarTools.ts.md#interface-useModeRepo) | function | ×1 | ×1 | The checkout the tool `kind` in the sidebar was opened for, null when it follows the session in front. | `src/frontend/components/ui/snap-view/sidebarTools.ts:82-84` |
| [`useOffersSidebar`](components/ui/SidebarTakeover.tsx.md#interface-useOffersSidebar) | function | ×1 | ×1 | Makes the sidebar claimable while the calling component, which draws it, is mounted. | `src/frontend/components/ui/SidebarTakeover.tsx:53-58` |
| [`useReportCovered`](components/ui/snap-view/content.ts.md#interface-useReportCovered) | function | ×1 | ×1 | Reports from a side panel whether something covers the view `id` docked in it. | `src/frontend/components/ui/snap-view/content.ts:48-54` |
| [`useShownModeKind`](components/ui/snap-view/sidebarTools.ts.md#interface-useShownModeKind) | function | ×1 | ×1 | The mode in the sidebar, null without one. | `src/frontend/components/ui/snap-view/sidebarTools.ts:87-89` |
| [`useUnchangedItems`](components/diagram/useUnchangedItems.ts.md#interface-useUnchangedItems) | function | ×1 | ×2 | The given items, as the objects of the render before where their content is the same; so too the list and the parts of… | `src/frontend/components/diagram/useUnchangedItems.ts:60-63` |
| [`viewTabItem`](components/ui/snap-view/defineSnapView.ts.md#interface-viewTabItem) | function | ×1 | ×1 | What a tab shows for the view, null for one only its own tab renders. | `src/frontend/components/ui/snap-view/defineSnapView.ts:56-60` |
| [`watchOpenViews`](components/ui/snap-view/openViews.ts.md#interface-watchOpenViews) | function | ×1 | ×1 | Bring back the views open before a reload and follow renamed and deleted files until the returned function runs. | `src/frontend/components/ui/snap-view/openViews.ts:315-333` |
| [`wholeWords`](components/content/passages/shownText.ts.md#interface-wholeWords) | function | ×1 | ×1 | `range` with the words it begins and ends in taken whole. | `src/frontend/components/content/passages/shownText.ts:65-72` |
| [`zoomedAt`](components/diagram/useSurfaceCamera.ts.md#interface-zoomedAt) | function | ×1 | ×1 | The viewport at another zoom that keeps what lies at `anchor`, a point of the box, in place. | `src/frontend/components/diagram/useSurfaceCamera.ts:64-67` |

**`ErrorText`** · `src/frontend/components/ui/ErrorText.tsx:5-8` · function · ×104 files · ×342 uses

```tsx
export function ErrorText({ children, className }: { children?: ReactNode; className?: string })
```

**`LaTeXMarkdown`** · `src/frontend/components/content/LaTeXMarkdown.tsx:11-16` · constant · ×42 files · ×69 uses

```tsx
export const LaTeXMarkdown
```

Render markdown with KaTeX math, diagrams and optional editing via `onContentChange`.

**`IconButton`** · `src/frontend/components/ui/IconButton.tsx:21-33` · function · ×36 files · ×73 uses

```tsx
export function IconButton({ icon: Icon, label, onClick, onPointerDown, disabled, danger, isPressed, className }: IconButtonProps)
```

**`StatusDot`** · `src/frontend/components/ui/StatusDot.tsx:51-91` · function · ×31 files · ×40 uses

```tsx
export function StatusDot({ tone, hollow = false, large = false, share = 0, label, icon: Icon, className }: {
  tone: StatusTone
  /** Draws only the ring. */
  hollow?: boolean
  large?: boolean
  /** Progress from 0 to 1, drawn as an arc around the dot. With one, `hollow` and `icon` have no effect. */
  share?: number
  /** A sign inside the dot, where colour alone must not tell the state. It needs a larger size in `className`. */
  icon?: LucideIcon
  className?: string
  /** Says the state to a screen reader, where no text beside the dot does. */
  label?: string
})
```

**`LoadingPlaceholder`** · `src/frontend/components/ui/DocumentLoadState.tsx:22-26` · function · ×30 files · ×39 uses

```tsx
export function LoadingPlaceholder({ size = "panel" }: { size?: LoadStateSize })
```

The performance record of a tab counts its content as missing while it holds `data-loading-placeholder`

**`FloatingWindow`** · `src/frontend/components/ui/FloatingWindow.tsx:161-163` · function · ×17 files · ×38 uses

```tsx
export function FloatingWindow(props: FloatingWindowProps)
```

A modal window centered over the app; a click beside it and Escape call `onClose`.

- Hides with its tab and keeps its state
- Takes the focus on open unless a child already has it
- A `dialog` or `form` lies above the other windows and pads its content
- Gives the text fields inside a background, unless they have one

**`StatusTone`** · `src/frontend/components/ui/StatusDot.tsx:6` · type · ×13 files · ×16 uses

```tsx
export type StatusTone
```

`attention` waits on the user, `decision` on a choice of theirs, `landing` is finished work under review or merge.

**`LoadFailure`** · `src/frontend/components/ui/DocumentLoadState.tsx:7-19` · function · ×12 files · ×14 uses

```tsx
export function LoadFailure({ message, onRetry, size = "panel" }: { message: ReactNode; onRetry: () => void; size?: LoadStateSize })
```

**`ViewSwitch`** · `src/frontend/components/ui/ViewSwitch.tsx:11-36` · function · ×12 files · ×17 uses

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

**`StyledSelect`** · `src/frontend/components/ui/StyledSelect.tsx:24-74` · function · ×11 files · ×14 uses

```tsx
export function StyledSelect({ options, value, onChange, ariaLabel = "Select option", variant = "box", className, disabled = false, quiet = false }: StyledSelectProps)
```

Dropdown select with keyboard control: on the closed select the up and down arrows open the list, Home and End pick at once.

**`defineSnapView`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:50-53` · function · ×11 files · ×23 uses

```ts
export function defineSnapView(definition: SnapViewKind): SnapViewKind
```

**`Disclosure`** · `src/frontend/components/ui/Disclosure.tsx:63-90` · function · ×10 files · ×32 uses

```tsx
export function Disclosure({ summary, icon, actions, defaultOpen = false, open: openByOwner, onOpenChange, summaryClassName, between, children, className, contentClassName }: DisclosureProps)
```

A row that opens and closes the content below it. The content is mounted only while open, so closing loses its state.

**`LIBRARY_CLASS`** · `src/frontend/components/ui/Library.tsx:12` · constant · ×10 files · ×12 uses

```tsx
export const LIBRARY_CLASS
```

The box around a library. Its parts take their layout from the width of this box.

**`LibraryNote`** · `src/frontend/components/ui/Library.tsx:39-41` · function · ×10 files · ×40 uses

```tsx
export function LibraryNote({ children }: { children: ReactNode })
```

A quiet line in place of cards.

**`PRIMARY_BUTTON_CLASS`** · `src/frontend/components/ui/controlClasses.ts:8` · constant · ×10 files · ×12 uses

```ts
export const PRIMARY_BUTTON_CLASS
```

**`FileLinks`** · `src/frontend/components/content/LaTeXMarkdown.tsx:8` · re-export · ×9 files · ×16 uses

Defined in [`src/frontend/components/content/markdown/loadRenderer.ts`](components/content/markdown/loadRenderer.ts.md#interface-FileLinks)

**`FileLinks`** · `src/frontend/components/content/markdown/loadRenderer.ts:5-9` · interface · ×9 files · ×16 uses

```ts
export interface FileLinks
```

Local file links of an agent answer: relative ones resolve against `base`, `open` shows the absolute path.

**`InTopBar`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:49-52` · function · ×9 files · ×26 uses

```tsx
export function InTopBar({ name, children }: { name: TopBarSlotName; children: ReactNode })
```

Renders `children` into the `name` slot, or nothing while that slot is not mounted.

**`MenuPopover`** · `src/frontend/components/ui/MenuPopover.tsx:104-149` · function · ×9 files · ×18 uses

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

**`showContent`** · `src/frontend/components/ui/snap-view/content.ts:17-19` · function · ×9 files · ×10 uses

```ts
export function showContent({ kind }: SnapViewKind, params: Pick<SnapParams, "path" | "title">): string
```

Show `path` of `kind` beside the tab in front, in place of what an overview opened there before, or as a window without a tab. Returns the view's id.

**`FileTreeItem`** · `src/frontend/components/ui/file-tree/FileTree.tsx:50-104` · interface · ×8 files · ×31 uses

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

**`PlotElement`** · `src/frontend/components/content/PlotElement.tsx:106-258` · constant · ×8 files · ×10 uses

```tsx
export const PlotElement
```

Memoized: a canvas renders its plots anew on every frame of a pan or zoom

**`navigateView`** · `src/frontend/components/ui/snap-view/openViews.ts:249-253` · function · ×8 files · ×10 uses

```ts
export function navigateView(id: string, params: Partial<SnapParams>)
```

Point the view at something else of its kind; its content stays mounted.

**`usePillPopover`** · `src/frontend/components/ui/PillPopover.tsx:43-62` · function · ×8 files · ×8 uses

```tsx
export function usePillPopover(onClose: () => void = closeNothing): PillPopoverState
```

Open state of a `PillPopover`: a press outside its trigger and panel or Escape closes it, closing puts focus inside the panel back on the trigger, then runs `onClose`.

**`LibraryPageHead`** · `src/frontend/components/ui/Library.tsx:116-123` · function · ×7 files · ×8 uses

```tsx
export function LibraryPageHead({ place, actions }: { place?: ReactNode; actions?: ReactNode })
```

The top row of a card's page: where the page belongs and its actions.

**`LibraryScroll`** · `src/frontend/components/ui/Library.tsx:34-36` · function · ×7 files · ×18 uses

```tsx
export function LibraryScroll({ children }: { children: ReactNode })
```

The scrolling part below the search or a page's head.

**`PillPopover`** · `src/frontend/components/ui/PillPopover.tsx:83-161` · function · ×7 files · ×14 uses

```tsx
export function PillPopover({
  popover, triggerLabel, triggerContent, triggerClassName, disabled, label, placement = "above", align = "start", panelClassName, onKeyDown, portal, children,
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

**`openViews`** · `src/frontend/components/ui/snap-view/openViews.ts:54` · constant · ×7 files · ×11 uses

```ts
export const openViews
```

In stacking order, the last one on top.

**`useIsContentShown`** · `src/frontend/components/ui/snap-view/content.ts:57-66` · function · ×7 files · ×8 uses

```ts
export function useIsContentShown(id: string): boolean
```

Whether the view `id` can be seen: false beside a tab that is not in front or behind another tab of the side panel.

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

**`Passages`** · `src/frontend/components/content/passages/Passages.tsx:62-178` · function · ×6 files · ×6 uses

```tsx
export function Passages({ root, recipient, read, documentKey, isPartial = false, scopes, onAdded, linesAt, canComment = true, isShown = true, renderAsk, onPoint }: PassagesProps)
```

**`QUIET_BUTTON_CLASS`** · `src/frontend/components/ui/controlClasses.ts:10` · constant · ×6 files · ×11 uses

```ts
export const QUIET_BUTTON_CLASS
```

**`ROW_SWITCH_CLASSES`** · `src/frontend/components/ui/ViewSwitch.tsx:5-9` · constant · ×6 files · ×6 uses

```tsx
export const ROW_SWITCH_CLASSES
```

The look of a switch in a sidebar's row: text alone, the chosen option brighter.

**`SidePanelScroll`** · `src/frontend/components/ui/SidePanel.tsx:273-352` · function · ×6 files · ×12 uses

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

**`TopBarSlot`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:31-35` · function · ×6 files · ×46 uses

```tsx
export function TopBarSlot({ name, children }: { name: TopBarSlotName; children: (ref: RefCallback<HTMLElement>) => ReactNode })
```

Registers the element `children` puts `ref` on as the `name` slot of the nearest provider.

**`closeView`** · `src/frontend/components/ui/snap-view/openViews.ts:261-265` · function · ×6 files · ×6 uses

```ts
export function closeView(id: string)
```

Close the view wherever it shows; one that its tab renders is only put away.

**`useIsToolShown`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:100-105` · function · ×6 files · ×6 uses

```ts
export function useIsToolShown(id: string): boolean
```

Whether the tool's view `id` can be seen: false in a collapsed sidebar or a tab that is not in front.

**`AskProps`** · `src/frontend/components/content/passages/Passages.tsx:30` · interface · ×5 files · ×6 uses

```tsx
export interface AskProps
```

**`Collapse`** · `src/frontend/components/ui/Collapse.tsx:16-36` · function · ×5 files · ×10 uses

```tsx
export function Collapse({ open, children, ...props }: CollapseProps)
```

**`FileImage`** · `src/frontend/components/content/MissingFile.tsx:44-49` · function · ×5 files · ×5 uses

```tsx
export function FileImage({ src, name, missingClassName, alt = name, ...props }: FileMediaProps & Omit<ComponentProps<"img">, "src" | "onError">)
```

**`LibrarySearch`** · `src/frontend/components/ui/Library.tsx:23-31` · function · ×5 files · ×5 uses

```tsx
export function LibrarySearch({ label, query, onQuery, actions }: { label: string; query: string; onQuery: (query: string) => void; actions?: ReactNode })
```

**`OpenView`** · `src/frontend/components/ui/snap-view/openViews.ts:19-37` · interface · ×5 files · ×6 uses

```ts
export interface OpenView extends SnapParams
```

**`PickerGroup`** · `src/frontend/components/ui/CommandPicker.tsx:30` · interface · ×5 files · ×7 uses

```tsx
export interface PickerGroup<T>
```

Section of a picker list, headed by its `label`.

**`SEPARATOR`** · `src/frontend/components/ui/ToolbarButtons.tsx:8` · constant · ×5 files · ×8 uses

```tsx
export const SEPARATOR
```

**`TopBarSlotProvider`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:20-28` · function · ×5 files · ×10 uses

```tsx
export function TopBarSlotProvider({ children }: { children: ReactNode })
```

A scope of slots: what lies inside sees only the slots registered inside.

**`useShownContent`** · `src/frontend/components/ui/snap-view/content.ts:29-32` · function · ×5 files · ×5 uses

```ts
export function useShownContent({ kind }: Pick<SnapViewKind, "kind">): string | null
```

The `path` of `kind` last opened beside the tab in front or in a window, null without one.

**`useUnchangedValue`** · `src/frontend/components/diagram/useUnchangedItems.ts:54-57` · function · ×5 files · ×7 uses

```ts
export function useUnchangedValue<T>(value: T): T
```

The value given in the render before while its content is the same, else the new one. Memoize `value`: each new object is compared in full.

**`CommentTray`** · `src/frontend/components/content/passages/CommentTray.tsx:15-53` · function · ×4 files · ×4 uses

```tsx
export function CommentTray({ recipient, onSend, isSending = false, className }: {
  recipient: string
  /** Absent above a composer, whose next message takes them along. */
  onSend?: () => void
  isSending?: boolean
  className?: string
})
```

**`Field`** · `src/frontend/components/ui/Field.tsx:11-19` · function · ×4 files · ×14 uses

```tsx
export function Field({ label, children, compact = false }: { label: string; children: ReactNode; compact?: boolean })
```

**`FileTree`** · `src/frontend/components/ui/file-tree/FileTree.tsx:490-519` · function · ×4 files · ×7 uses

```tsx
export function FileTree<T>({ items, controller, label, loading, create, headerActions, renderBeforeItem, onMoveToRoot, hidesLabel }: FileTreeProps<T>)
```

Shows `items` as a tree. A failed create, move or rename shows its reason in the tree.

**`FloatingPicker`** · `src/frontend/components/ui/CommandPicker.tsx:479-487` · function · ×4 files · ×4 uses

```tsx
export function FloatingPicker<T>({ onClose, panelClassName, ...list }: PickerListProps<T> & { onClose: () => void; panelClassName?: string })
```

Picker without a trigger, open while mounted: the list docks under the top bar's left end, or beside its preview.

**`HtmlFrame`** · `src/frontend/components/content/HtmlFrame.tsx:53-87` · function · ×4 files · ×4 uses

```tsx
export function HtmlFrame({ html, title, bridge, onScriptError }: HtmlFrameProps)
```

**`ICON_BUTTON_CLASS`** · `src/frontend/components/ui/controlClasses.ts:12` · constant · ×4 files · ×5 uses

```ts
export const ICON_BUTTON_CLASS
```

**`LIBRARY_ICON_CLASS`** · `src/frontend/components/ui/Library.tsx:16` · constant · ×4 files · ×9 uses

```tsx
export const LIBRARY_ICON_CLASS
```

Icon buttons on a card or a section's row.

**`LazyPdfViewer`** · `src/frontend/components/content/LazyPdfViewer.tsx:10` · constant · ×4 files · ×4 uses

```tsx
export const LazyPdfViewer
```

Import both only from here: one static import puts react-pdf and pdf.js back into the importer's bundle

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

**`PdfDocument`** · `src/frontend/components/content/pdf/pdfLayout.ts:4` · type · ×4 files · ×7 uses

```ts
export type PdfDocument
```

**`PillTabs`** · `src/frontend/components/ui/PillTabs.tsx:38-97` · function · ×4 files · ×4 uses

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

**`PopoverSelector`** · `src/frontend/components/ui/PopoverSelector.tsx:56-147` · function · ×4 files · ×4 uses

```tsx
export function PopoverSelector<T>({
  triggerLabel, triggerContent, triggerClassName, label, categories, itemKey, isSelected, renderItem, onSelect,
  onReorderCategories, footer, switcher, headerAction, view, emptyText = "Nothing to select", placement = "above", panelClassName, onClose,
}: PopoverSelectorProps<T>)
```

Pill trigger opening a list to pick one item from. The up and down arrows move through the items, Enter or Space picks, Escape closes.

**`SIDEBAR_CARD_CLASS`** · `src/frontend/components/ui/SidePanel.tsx:84` · constant · ×4 files · ×4 uses

```tsx
export const SIDEBAR_CARD_CLASS
```

Look of a sidebar card, for every floating card that should read as one.

**`SidePanel`** · `src/frontend/components/ui/SidePanel.tsx:218-263` · function · ×4 files · ×8 uses

```tsx
export function SidePanel({ open, onShut, onArrived, label, className, children, ref, ...placement }: SidePanelProps)
```

A sidebar card at the `side` edge of the window, or a sheet at the bottom of its column. Scrolling content goes in a `SidePanelScroll`.

The content stays mounted while the panel is closed, then inert, and when `side` changes.

**`VisualOutputs`** · `src/frontend/components/content/VisualActions.tsx:32-34` · function · ×4 files · ×8 uses

```tsx
export function VisualOutputs({ children }: { children: ReactNode })
```

Marks `children` as the output of a chat or thread, whose visuals can be saved.

**`frontTab`** · `src/frontend/components/ui/snap-view/content.ts:11` · constant · ×4 files · ×6 uses

```ts
export const frontTab
```

Id of the tab in front, null before there is one; set by the app.

**`isResizing`** · `src/frontend/components/ui/center.ts:77` · constant · ×4 files · ×7 uses

```ts
export const isResizing
```

While the user drags the edge of a sidebar or the seam between document and editor.

**`openSnapView`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:73-75` · function · ×4 files · ×4 uses

```ts
export function openSnapView({ kind }: SnapViewKind, params: SnapParams, rect?: SnapRect): string
```

Show the view as a window on top, wherever it was open before; `rect` places it. Returns its id.

**`snapViewKind`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:63-65` · function · ×4 files · ×5 uses

```ts
export function snapViewKind(kind: string): SnapViewKind | undefined
```

The definition of an open view, undefined for one stored by a version that had another kind.

**`useDetachDrag`** · `src/frontend/components/ui/snap-view/detachDrag.ts:83-125` · function · ×4 files · ×5 uses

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

**`COMPOSER_ICON_BUTTON`** · `src/frontend/components/ui/ComposerMicButton.tsx:8` · constant · ×3 files · ×3 uses

```tsx
export const COMPOSER_ICON_BUTTON
```

**`ConfirmDialog`** · `src/frontend/components/ui/Dialog.tsx:12-44` · function · ×3 files · ×4 uses

```tsx
export function ConfirmDialog({ open, icon, title, body, confirmLabel, onConfirm, onCancel }: {
  open: boolean
  icon: LucideIcon
  title: string
  body: string
  confirmLabel: string
  onConfirm: () => void
  onCancel: () => void
})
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

**`ElevationProvider`** · `src/frontend/components/ui/ElevatedContainer.tsx:13-15` · function · ×3 files · ×6 uses

```tsx
export function ElevationProvider({ base = 0, children }: { base?: number; children: React.ReactNode })
```

Starts the nesting of the containers below at `base`.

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

**`ListRow`** · `src/frontend/components/ui/ListRow.tsx:44-70` · function · ×3 files · ×4 uses

```tsx
export function ListRow({ title, mark, meta, end, note, actions = [], label, isShown = false, isMuted = false, onOpen, className }: ListRowProps)
```

**`MissingFile`** · `src/frontend/components/content/MissingFile.tsx:10-22` · function · ×3 files · ×3 uses

```tsx
export function MissingFile({ name, fontSize = 12, className }: { name: string; fontSize?: number; className?: string })
```

Says that the file `name` is missing; `fontSize` (px) scales the whole notice.

**`PanelToggleButton`** · `src/frontend/components/ui/PanelToggleButton.tsx:9-26` · function · ×3 files · ×6 uses

```tsx
export function PanelToggleButton({ open, onClick, openLabel, closeLabel, side = "right" }: {
  open: boolean
  onClick: () => void
  openLabel: string
  closeLabel: string
  side?: "left" | "right"
})
```

**`PictureHost`** · `src/frontend/components/diagram/PictureHost.tsx:18-24` · function · ×3 files · ×6 uses

```tsx
export function PictureHost({ isFilled, className, ...divProps }: PictureHostProps)
```

A `div` that a drawn diagram inside it fills while `isFilled`; the box needs a height of its own then.

**`Placement`** · `src/frontend/components/ui/TreeGuides.tsx:28` · interface · ×3 files · ×7 uses

```tsx
export interface Placement
```

Where a row sits in the tree; `continues` tells per level above whether its guide runs on past the row.

**`RENDER_WIDTH`** · `src/frontend/components/content/pdf/pdfLayout.ts:8` · constant · ×3 files · ×3 uses

```ts
export const RENDER_WIDTH
```

Widest a page draws at zoom 1, in px.

**`ROOT_PLACEMENT`** · `src/frontend/components/ui/TreeGuides.tsx:30` · constant · ×3 files · ×4 uses

```tsx
export const ROOT_PLACEMENT: Placement
```

**`SIDE_CARD_INSET_PX`** · `src/frontend/components/ui/SidePanel.tsx:15` · constant · ×3 files · ×6 uses

```tsx
export const SIDE_CARD_INSET_PX
```

Distances of an open card to the window's edges: `mt-3.5`, `mb-5` and the gutter.

**`SMALL_FIELD_CLASS`** · `src/frontend/components/ui/controlClasses.ts:6` · constant · ×3 files · ×5 uses

```ts
export const SMALL_FIELD_CLASS
```

For a field within a menu or popover.

**`SessionCard`** · `src/frontend/components/ui/SessionCard.tsx:20-36` · function · ×3 files · ×3 uses

```tsx
export function SessionCard({ title, mark, place, at, now, snippet }: SessionCardProps)
```

**`Skeleton`** · `src/frontend/components/ui/Skeleton.tsx:8-17` · function · ×3 files · ×3 uses

```tsx
export function Skeleton({ className }: SkeletonProps)
```

**`SnapRect`** · `src/frontend/components/ui/snap-view/openViews.ts:7` · interface · ×3 files · ×4 uses

```ts
export interface SnapRect
```

**`SnapSlot`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:51-68` · function · ×3 files · ×9 uses

```tsx
export function SnapSlot({ id, isFront = false, className }: { id: string; isFront?: boolean; className?: string })
```

Where the content of view `id` shows. Of several, the one `isFront` or else the one mounted last holds it; when that one goes, the next takes over.

**`Spinner`** · `src/frontend/components/ui/Spinner.tsx:6-12` · function · ×3 files · ×5 uses

```tsx
export function Spinner({ label }: { label: string })
```

**`TREE_LABEL_TEXT`** · `src/frontend/components/ui/TreeGuides.tsx:24` · constant · ×3 files · ×5 uses

```tsx
export const TREE_LABEL_TEXT
```

A row's label text; the caller adds its ink.

**`TREE_LINE_HEIGHT_PX`** · `src/frontend/components/ui/TreeGuides.tsx:12` · constant · ×3 files · ×6 uses

```tsx
export const TREE_LINE_HEIGHT_PX
```

One line of a row.

**`TREE_ROW`** · `src/frontend/components/ui/TreeGuides.tsx:22` · constant · ×3 files · ×3 uses

```tsx
export const TREE_ROW
```

A row's frame.

**`TreeChevron`** · `src/frontend/components/ui/TreeGuides.tsx:64-66` · function · ×3 files · ×4 uses

```tsx
export function TreeChevron({ isOpen }: { isOpen: boolean })
```

A chevron that turns while its row is open.

**`TreeLead`** · `src/frontend/components/ui/TreeGuides.tsx:86-114` · function · ×3 files · ×4 uses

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

**`TreeMark`** · `src/frontend/components/ui/TreeGuides.tsx:69-83` · function · ×3 files · ×8 uses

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

**`WholeOutput`** · `src/frontend/components/content/WholeOutput.tsx:10-18` · function · ×3 files · ×6 uses

```tsx
export function WholeOutput({ text, shortened, children }: {
  text: string
  shortened: ShortenedOutput | undefined
  children: (text: string) => ReactNode
})
```

**`centerNeeds`** · `src/frontend/components/ui/center.ts:9` · constant · ×3 files · ×3 uses

```ts
export const centerNeeds
```

What the chat in front needs: its top bar with the model name at its shortest. Measured by that bar, this until there is one.

**`centerYield`** · `src/frontend/components/ui/center.ts:59` · constant · ×3 files · ×4 uses

```ts
export const centerYield
```

Runs when the user pushes the sidebar of this side over the center, in place of covering it. Null: the sidebar covers it.

**`childPlacement`** · `src/frontend/components/ui/TreeGuides.tsx:32-35` · function · ×3 files · ×7 uses

```tsx
export function childPlacement(parent: Placement, isLast: boolean): Placement
```

**`commentsFor`** · `src/frontend/components/content/passages/commentStore.ts:29-36` · function · ×3 files · ×4 uses

```ts
export function commentsFor(recipient: string): readonly PassageComment[]
```

**`floatViewsOfTab`** · `src/frontend/components/ui/snap-view/openViews.ts:279-282` · function · ×3 files · ×3 uses

```ts
export function floatViewsOfTab(tabId: string)
```

For a tab that goes without the user closing it: the views docked in it become windows, its own one goes with it.

**`isSidebarBeside`** · `src/frontend/components/ui/center.ts:41` · constant · ×3 files · ×4 uses

```ts
export const isSidebarBeside
```

The left sidebar lies open beside the center. A right panel dragged over the center then meets it, and both look like one card.

**`loadMarkdownRenderer`** · `src/frontend/components/content/markdown/loadRenderer.ts:50-53` · function · ×3 files · ×3 uses

```ts
export function loadMarkdownRenderer(): void
```

Load the renderer unless it is there; a load that failed is tried again by the next call.

**`rightPanel`** · `src/frontend/components/ui/center.ts:30-38` · constant · ×3 files · ×4 uses

```ts
export const rightPanel
```

The side panel of the tab in front, null before there is one.

**`sidebarTakeover`** · `src/frontend/components/ui/SidebarTakeover.tsx:28` · constant · ×3 files · ×6 uses

```tsx
export const sidebarTakeover
```

**`textStartPx`** · `src/frontend/components/ui/TreeGuides.tsx:38` · constant · ×3 files · ×8 uses

```tsx
export const textStartPx
```

Where a row's text starts after `slots` mark-wide slots (its mark, a chevron).

**`toggleMode`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:244-254` · function · ×3 files · ×3 uses

```ts
export function toggleMode(tool: SnapViewKind, { repo = null, isOfRepo = false }: { repo?: string | null; isOfRepo?: boolean } = {})
```

Enter the mode, or leave it when it is on screen, with `isOfRepo` only for the same `repo`. A tool in a window closes, or with `isOfRepo` shows another `repo` first. Without a `repo` it opens only when it has something for the session in front.

**`useDiagramDetail`** · `src/frontend/components/diagram/useDiagramDetail.ts:23` · constant · ×3 files · ×3 uses

```ts
export const useDiagramDetail
```

The detail level of the surrounding `DiagramSurface`, `full` outside of one.

**`useFileTree`** · `src/frontend/components/ui/file-tree/useFileTree.ts:26-50` · function · ×3 files · ×3 uses

```ts
export function useFileTree({ storageKey, defaultExpanded = [] }: { storageKey?: string; defaultExpanded?: readonly string[] } = {}): FileBranchController
```

Open branches by id. With `storageKey` they are remembered on this device and shared by the trees with that key.

**`useLoadFailure`** · `src/frontend/components/content/MissingFile.tsx:29-35` · function · ×3 files · ×3 uses

```tsx
export function useLoadFailure(source: string | undefined)
```

**`useProjectFilter`** · `src/frontend/components/ui/CommandPicker.tsx:434-457` · function · ×3 files · ×3 uses

```tsx
export function useProjectFilter(projects: readonly string[], extras: readonly string[] = [])
```

Filter of a picker that Tab / Shift+Tab cycles through "All", `projects` and `extras`, views that are no project.

- `active`: the chosen project or extra, null for All
- `bar`: for the picker's `header`, null while there is nothing to choose
- `onKeyDown`: call it first in the picker's `onKeyDown`, true when it took the key

**`useSendComments`** · `src/frontend/components/content/passages/useSendComments.ts:10-31` · function · ×3 files · ×3 uses

```ts
export function useSendComments(recipient: string, { prepare, submit, onError }: {
  prepare?: () => Promise<void>
  submit: (message: string) => Promise<boolean>
  onError: (message: string | null) => void
})
```

`prepare` runs first, e.g. to save the text the lines count in; `submit` answers whether the agent has the message.

**`useTopBarSlot`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:38-40` · function · ×3 files · ×10 uses

```tsx
export function useTopBarSlot(name: TopBarSlotName): HTMLElement | null
```

The element registered as the `name` slot, null while none is mounted.

**`visualTitle`** · `src/frontend/components/content/visualFiles.ts:10` · constant · ×3 files · ×3 uses

```ts
export const visualTitle
```

The file name without the ending of a visual.

**`AppPreviewFrame`** · `src/frontend/components/content/AppPreviewFrame.tsx:6-18` · function · ×2 files · ×2 uses

```tsx
export function AppPreviewFrame({ title, src, ref }: { title: string; src: string; ref?: Ref<HTMLIFrameElement> })
```

**`ArchitectureIcon`** · `src/frontend/components/ui/ArchitectureIcon.tsx:2-14` · function · ×2 files · ×2 uses

```tsx
export function ArchitectureIcon({ className }: { className?: string })
```

Icon of layered planes, drawn like lucide icons.

**`AskCard`** · `src/frontend/components/content/passages/PassageCards.tsx:59-97` · function · ×2 files · ×2 uses

```tsx
export function AskCard({ answer: { answer, isStreaming, error, ask, stop }, onClose, ...card }: CardProps & { answer: PassageAnswer })
```

Asks and shows the answer in place; another question may follow, the card stays until it is closed.

**`AssistantChat`** · `src/frontend/components/content/AssistantChat.tsx:139-196` · function · ×2 files · ×2 uses

```tsx
export function AssistantChat({ chat, inputLabel, placeholder, disabled = false, surfaceClassName = "bg-surface", renderActions }: {
  chat: AssistantChatState
  inputLabel: string
  placeholder?: string
  disabled?: boolean
  surfaceClassName?: string
  renderActions?: (content: string) => ReactNode
})
```

Message list and composer. `renderActions` adds controls under finished replies, not under failed ones; `surfaceClassName` is the background of the user's messages.

**`BARRIER_TOP`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:35` · constant · ×2 files · ×2 uses

```tsx
export const BARRIER_TOP
```

Where a page below the bar starts, as `top-*`, `pt-*` and in px. Literals, since Tailwind cannot read computed classes.

**`BoardColumn`** · `src/frontend/components/ui/BoardColumn.tsx:27-47` · function · ×2 files · ×4 uses

```tsx
export function BoardColumn({ title, titleAs: Title = "span", count, countExtra, marker, action, bodyProps, children, footer, className, ...frameProps }: BoardColumnProps)
```

**`ComposerEditorHandle`** · `src/frontend/components/ui/ComposerEditor.tsx:32-37` · interface · ×2 files · ×2 uses

```tsx
export interface ComposerEditorHandle
```

**`ComposerMicButton`** · `src/frontend/components/ui/ComposerMicButton.tsx:14-44` · function · ×2 files · ×2 uses

```tsx
export function ComposerMicButton({ value, onValueChange, disabled }: { value: string; onValueChange: (value: string) => void; disabled?: boolean })
```

Starts and stops a dictation. The transcript streams in a panel above the nearest positioned ancestor and is appended
to `value` on stop. `disabled` blocks starting only: a running recording can always be stopped.

**`ConnectionDrawing`** · `src/frontend/components/diagram/DiagramShapes.tsx:74-106` · constant · ×2 files · ×2 uses

```tsx
export const ConnectionDrawing
```

**`ConnectionStatus`** · `src/frontend/components/ui/ConnectionStatus.tsx:15-24` · function · ×2 files · ×2 uses

```tsx
export function ConnectionStatus({ className }: { className?: string })
```

**`DataTable`** · `src/frontend/components/ui/DataTable.tsx:51-110` · function · ×2 files · ×2 uses

```tsx
export function DataTable<R extends Row>({ rows, columns, sort: initialSort, filter = false, onRowClick }: DataTableProps<R>)
```

**`DiagramCard`** · `src/frontend/components/diagram/DiagramCard.tsx:36-55` · function · ×2 files · ×4 uses

```tsx
export function DiagramCard({ kind, header, selected = false, emphasis = "normal", className, children, ...domProps }: DiagramCardProps)
```

**`DiagramLine`** · `src/frontend/components/diagram/DiagramLine.tsx:58-97` · function · ×2 files · ×3 uses

```tsx
export function DiagramLine({ points, shape = "elbow", emphasis = "normal", selected = false, pattern = "solid", isActive = false, color, arrow = true, label, labelAbove, isLabelEdited = false, children }: DiagramLineProps)
```

**`DiagramSurface`** · `src/frontend/components/diagram/DiagramSurface.tsx:65-131` · function · ×2 files · ×3 uses

```tsx
export function DiagramSurface<FlowNode extends Node, FlowEdge extends Edge>({
  nodes, edges, mode, framing, autoFit = false, hostScale, label, toolbar, children, ref, onNodesChange, ...flowProps
}: DiagramSurfaceProps<FlowNode, FlowEdge>)
```

A diagram on a canvas to pan and zoom; fills its parent's box.

**`DiagramSurfaceHandle`** · `src/frontend/components/diagram/DiagramSurface.tsx:21-34` · interface · ×2 files · ×2 uses

```tsx
export interface DiagramSurfaceHandle<FlowNode extends Node = Node, FlowEdge extends Edge = Edge>
```

**`EDITOR_PAGE`** · `src/frontend/components/ui/pages.ts:4` · constant · ×2 files · ×2 uses

```ts
export const EDITOR_PAGE
```

Neovim's page, like the PDF's (`.pdf-page`).

**`EditorSection`** · `src/frontend/components/ui/EditorPage.tsx:45-52` · function · ×2 files · ×4 uses

```tsx
export function EditorSection({ name, actions, children }: { name: string; actions?: ReactNode; children: ReactNode })
```

**`FRAMED_PAGE`** · `src/frontend/components/ui/pages.ts:13` · constant · ×2 files · ×3 uses

```ts
export const FRAMED_PAGE
```

A page that fills a window or panel, whose frame is its card.

**`FileVideo`** · `src/frontend/components/content/MissingFile.tsx:51-55` · function · ×2 files · ×2 uses

```tsx
export function FileVideo({ src, name, missingClassName, ...props }: FileMediaProps & Omit<ComponentProps<"video">, "src" | "onError">)
```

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

**`MIN_CONTENT_PX`** · `src/frontend/components/ui/center.ts:11` · constant · ×2 files · ×2 uses

```ts
export const MIN_CONTENT_PX
```

Narrowest document or canvas in the left sidebar.

**`MIN_PANEL_PX`** · `src/frontend/components/ui/center.ts:17` · constant · ×2 files · ×2 uses

```ts
export const MIN_PANEL_PX
```

Narrowest right panel beside the center.

**`MarkdownBlock`** · `src/frontend/components/content/MarkdownBlock.tsx:18-39` · function · ×2 files · ×2 uses

```tsx
export function MarkdownBlock({ text, onOpenLine, isLineOpenable = () => false }: {
  text: string
  onOpenLine?: (line: number) => void
  isLineOpenable?: (line: number) => boolean
})
```

`onOpenLine` gets the 0-based number of a clicked line that `isLineOpenable` accepts.

**`Meter`** · `src/frontend/components/ui/Meter.tsx:2-6` · function · ×2 files · ×2 uses

```tsx
export function Meter({ percent }: { percent: number })
```

Hairline bar filled to `percent`, at most to its end.

**`OwnSnapContent`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:99-121` · function · ×2 files · ×6 uses

```tsx
export function OwnSnapContent({ id, isInFrame, children }: { id: string; isInFrame: boolean; children: ReactNode })
```

Content of the view `id` that the calling tab renders itself, so it keeps the tab's contexts and state wherever it shows.
The tab also renders a `SnapSlot` for the time no frame shows it; `isInFrame` tells whether one does.

**`PAGE_SIDE_GAP`** · `src/frontend/components/content/pdf/pdfLayout.ts:12` · constant · ×2 files · ×2 uses

```ts
export const PAGE_SIDE_GAP
```

Px left and right of a fitted page.

**`PDF_SCOPES`** · `src/frontend/components/content/pdf/pdfPassages.ts:21-30` · constant · ×2 files · ×2 uses

```ts
export const PDF_SCOPES: PassageScopes
```

**`PUT_AWAY`** · `src/frontend/components/ui/snap-view/openViews.ts:42` · constant · ×2 files · ×2 uses

```ts
export const PUT_AWAY
```

`dockedIn` of a view that shows nowhere but keeps e.g. unsaved text: a closed one that its tab renders, or one a tool covers in the left sidebar.

**`PdfPageBox`** · `src/frontend/components/content/PdfViewer.tsx:24` · type · ×2 files · ×2 uses

```tsx
export type PdfPageBox
```

Page `width`, and the space above the first page and below the last, in px.

**`PdfReveal`** · `src/frontend/components/content/PdfViewer.tsx:27` · type · ×2 files · ×2 uses

```tsx
export type PdfReveal
```

A spot to bring into view: the page's first text line that holds one of `words`, else `y` PDF points down from its top. A new `key` reveals it again.

**`PdfWord`** · `src/frontend/components/content/pdf/pdfText.ts:12` · type · ×2 files · ×2 uses

```ts
export type PdfWord
```

The word at a double-clicked spot: `text` (empty when none), the clicked character's `offset` in it in code points, and its `occurrence` among the equal words of its rendered line, both 0-based.

**`PlotDraft`** · `src/frontend/components/content/PlotDraft.tsx:6-12` · function · ×2 files · ×2 uses

```tsx
export function PlotDraft({ url, name }: { url: string; name: string })
```

**`ReadPassage`** · `src/frontend/components/content/passages/Passages.tsx:20-26` · interface · ×2 files · ×2 uses

```tsx
export interface ReadPassage
```

What a surface knows about a selected range.

**`RowAction`** · `src/frontend/components/ui/ListRow.tsx:11-17` · interface · ×2 files · ×3 uses

```tsx
export interface RowAction
```

**`SESSION_TEXT_WIDTH`** · `src/frontend/components/ui/SessionCard.tsx:5` · constant · ×2 files · ×2 uses

```tsx
export const SESSION_TEXT_WIDTH
```

**`SIDEBAR_DOCK`** · `src/frontend/components/ui/snap-view/openViews.ts:40` · constant · ×2 files · ×2 uses

```ts
export const SIDEBAR_DOCK
```

`dockedIn` of the view in the left sidebar.

**`SMALL_ICON_BUTTON_CLASS`** · `src/frontend/components/ui/controlClasses.ts:15` · constant · ×2 files · ×3 uses

```ts
export const SMALL_ICON_BUTTON_CLASS
```

For an icon at the end of a menu row.

**`SNAP_OUT_PX`** · `src/frontend/components/ui/center.ts:64` · constant · ×2 files · ×3 uses

```ts
export const SNAP_OUT_PX
```

Pointer travel that pulls it off again: longer, so that a snap holds against a trembling hand.

**`SelectedPassage`** · `src/frontend/components/content/passages/Passages.tsx:28` · interface · ×2 files · ×3 uses

```tsx
export interface SelectedPassage extends ReadPassage
```

**`ShapeDrawing`** · `src/frontend/components/diagram/DiagramShapes.tsx:48-72` · constant · ×2 files · ×3 uses

```tsx
export const ShapeDrawing
```

**`SidebarTakeoverContent`** · `src/frontend/components/ui/SidebarTakeover.tsx:129-149` · function · ×2 files · ×4 uses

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

**`SnapViewKind`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:8-30` · interface · ×2 files · ×2 uses

```ts
export interface SnapViewKind
```

**`StaticRow`** · `src/frontend/components/ui/Disclosure.tsx:47-60` · function · ×2 files · ×3 uses

```tsx
export function StaticRow({ summary, icon, actions, summaryClassName, between, className }: StaticRowProps)
```

A row with nothing to open: a blank where a fold-out row has its chevron.

**`StatusCardHead`** · `src/frontend/components/ui/ListRow.tsx:78-80` · function · ×2 files · ×2 uses

```tsx
export function StatusCardHead(row: Omit<ListRowProps, "className">)
```

The line at the top of a `StatusCard`.

**`TopBarExtra`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:24-32` · function · ×2 files · ×6 uses

```tsx
export function TopBarExtra({ collapsed, children }: { collapsed: boolean; children: ReactNode })
```

Part of a control that collapses when the bar is short of room.

**`TopBarPill`** · `src/frontend/components/ui/top-bar/TopBar.tsx:207-211` · function · ×2 files · ×39 uses

```tsx
export function TopBarPill({ children, ref, canShrink = false }: { children?: ReactNode; ref?: Ref<HTMLDivElement>; canShrink?: boolean })
```

A solid pill around selectors and readouts, hidden when empty. It keeps its size in a narrow bar unless it `canShrink`, which one per bar may.

**`TreeMetaColumn`** · `src/frontend/components/ui/TreeGuides.tsx:117` · interface · ×2 files · ×2 uses

```tsx
export interface TreeMetaColumn<Key extends string = string>
```

A right-aligned meta column, `chars` characters wide.

**`TreeMetaHeaders`** · `src/frontend/components/ui/TreeGuides.tsx:145-147` · function · ×2 files · ×2 uses

```tsx
export function TreeMetaHeaders<Key extends string>(props: TreeMetaProps<Key>)
```

The headers of the meta columns, lined up with the values below.

**`TreeMetaValues`** · `src/frontend/components/ui/TreeGuides.tsx:140-142` · function · ×2 files · ×2 uses

```tsx
export function TreeMetaValues<Key extends string>({ texts, ...props }: TreeMetaProps<Key> & { texts: Record<Key, ReactNode> })
```

A row's meta values, each in its column.

**`UndoRedoButtons`** · `src/frontend/components/ui/ToolbarButtons.tsx:26-38` · function · ×2 files · ×2 uses

```tsx
export function UndoRedoButtons({ onUndo, onRedo, canUndo, canRedo }: {
  onUndo: () => void
  onRedo: () => void
  canUndo: boolean
  canRedo: boolean
})
```

**`commentsMessage`** · `src/frontend/components/content/passages/passage.ts:151-159` · function · ×2 files · ×2 uses

```ts
export function commentsMessage(comments: readonly PassageComment[]): string
```

`comments` as one message to an agent: each document named once, then its comments in reading order.

**`diagramColor`** · `src/frontend/components/diagram/DiagramShapes.tsx:11` · constant · ×2 files · ×2 uses

```tsx
export const diagramColor
```

**`elementOf`** · `src/frontend/components/content/passages/shownText.ts:7` · constant · ×2 files · ×2 uses

```ts
export const elementOf
```

`node` itself, or the element around a text.

**`enterMode`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:162-177` · function · ×2 files · ×2 uses

```ts
export function enterMode(tool: SnapViewKind, { path = lastToolPath(tool), repo = null, withCompanion = false }: Entering = {})
```

Open the tool in the sidebar as the mode of the tab in front, in place of the mode before.

**`floatOwnView`** · `src/frontend/components/ui/snap-view/openViews.ts:149-155` · function · ×2 files · ×2 uses

```ts
export function floatOwnView(kind: string, owner: string, params: SnapParams, rect?: SnapRect): string
```

Show the view that tab `owner` renders itself as a window on top. Returns its id.

**`frameFontSize`** · `src/frontend/components/content/MissingFile.tsx:25-27` · function · ×2 files · ×2 uses

```tsx
export function frameFontSize(width: number): number
```

The notice's `fontSize` in a frame `width` canvas units wide, readable at any zoom that shows the frame whole.

**`isDiagramPath`** · `src/frontend/components/content/visualFiles.ts:7` · constant · ×2 files · ×2 uses

```ts
export const isDiagramPath
```

**`isPlotPath`** · `src/frontend/components/content/visualFiles.ts:6` · constant · ×2 files · ×4 uses

```ts
export const isPlotPath
```

**`isRemoveRowKey`** · `src/frontend/components/ui/CommandPicker.tsx:141-145` · function · ×2 files · ×2 uses

```tsx
export function isRemoveRowKey(event: KeyboardEvent<HTMLInputElement>): boolean
```

A bare Delete with the search caret at its end (before that it edits the search): the key that removes the highlighted row.

**`isSidebarTool`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:91-93` · function · ×2 files · ×2 uses

```ts
export function isSidebarTool(view: OpenView): boolean
```

**`leftCover`** · `src/frontend/components/ui/center.ts:27` · constant · ×2 files · ×3 uses

```ts
export const leftCover
```

The left sidebar while it holds content, else null.

**`neighbourKey`** · `src/frontend/components/ui/CommandPicker.tsx:148-151` · function · ×2 files · ×2 uses

```tsx
export function neighbourKey(list: PickerKeyContext, key: string): string | undefined
```

The row after `key`, for the last one the row before it: where the highlight goes once `key`'s row is removed.

**`nestCards`** · `src/frontend/components/diagram/nestedNodes.ts:30-47` · function · ×2 files · ×2 uses

```ts
export function nestCards<Card extends NestableCard, Content extends object>(cards: readonly Card[], contentOf: (card: Card) => Content): Array<Content & NodePlacement>
```

React Flow nodes for the cards, parents before their children; `contentOf` gives the rest, such as `type` and `data`.

**`openSidebarTool`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:262-267` · function · ×2 files · ×2 uses

```ts
export function openSidebarTool(tool: SnapViewKind, path: string, repoIfClosed: string | null = null)
```

Show the tool at `path`: in its window when it has one, else as the mode of the tab in front, for the project `repoIfClosed` when it was not open.

**`ownedViewId`** · `src/frontend/components/ui/snap-view/openViews.ts:144-146` · function · ×2 files · ×2 uses

```ts
export function ownedViewId(kind: string, owner: string): string
```

Id of the view of `kind` that tab `owner` renders itself, open or not.

**`passageText`** · `src/frontend/components/content/passages/passageText.ts:20-30` · function · ×2 files · ×2 uses

```ts
export function passageText(range: Range, container: HTMLElement): string | null
```

The Markdown of `range`, the current selection, null when it reaches out of `container`.

**`readPdfPassage`** · `src/frontend/components/content/pdf/pdfPassages.ts:33-38` · function · ×2 files · ×2 uses

```ts
export function readPdfPassage(range: Range, document: PassageDocument): ReadPassage | null
```

The selected text when it lies on one page.

**`returnView`** · `src/frontend/components/ui/snap-view/openViews.ts:268-270` · function · ×2 files · ×3 uses

```ts
export function returnView(id: string)
```

Give the view back to the tab that owns it, which shows it in full again.

**`roundedPageClip`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:43-46` · function · ×2 files · ×2 uses

```tsx
export function roundedPageClip(width: string, { roundBottom = true, radius = "var(--radius-2xl)" }: { roundBottom?: boolean; radius?: string } = {}): string
```

`clip-path` that cuts a box to a centered `width` (CSS length) with rounded corners.

**`showInSidebar`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:142-146` · function · ×2 files · ×3 uses

```ts
export function showInSidebar(id: string)
```

`dockInSidebar`, with the sidebar open and nothing over it.

**`surfaceClass`** · `src/frontend/components/ui/PillPopover.tsx:16` · constant · ×2 files · ×2 uses

```tsx
export const surfaceClass
```

Raised card look shared by the panel and anything shown beside it.

**`toolButton`** · `src/frontend/components/ui/ToolbarButtons.tsx:10` · constant · ×2 files · ×2 uses

```tsx
export const toolButton
```

**`useAltKeyPicker`** · `src/frontend/components/ui/CommandPicker.tsx:463-476` · function · ×2 files · ×2 uses

```tsx
export function useAltKeyPicker(key: string, enabled = true): { open: boolean; show: () => void; close: () => void }
```

Open state of a `FloatingPicker` that Alt+`key` toggles in the active tab, except from a terminal.
Another tab coming to the front closes it.

**`useAssistantChat`** · `src/frontend/components/content/AssistantChat.tsx:70-96` · function · ×2 files · ×2 uses

```tsx
export function useAssistantChat(model: string, systemPrompt: string): AssistantChatState
```

A chat whose whole history and `systemPrompt` go with every turn; nothing is stored.

**`useComments`** · `src/frontend/components/content/passages/commentStore.ts:124-126` · function · ×2 files · ×2 uses

```ts
export function useComments(recipient: string): readonly PassageComment[]
```

**`useConnectionLines`** · `src/frontend/components/diagram/DiagramShapes.tsx:25-30` · function · ×2 files · ×2 uses

```tsx
export function useConnectionLines(shapes: readonly CanvasShape[], connections: readonly CanvasConnection[]): Map<string, ConnectionLine>
```

**`useDiagramTextMeasure`** · `src/frontend/components/diagram/DiagramShapes.tsx:14-23` · function · ×2 files · ×2 uses

```tsx
export function useDiagramTextMeasure(look: DiagramLook): (text: string) => number
```

Measures text in the look's font, anew once the fonts have loaded.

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

**`useMenuPopover`** · `src/frontend/components/ui/MenuPopover.tsx:30-38` · function · ×2 files · ×2 uses

```tsx
export function useMenuPopover({ escape = true }: { escape?: boolean } = {}): MenuPopoverState
```

Open state of a trigger and its menu, closed by a press outside `ref` and, with `escape`, by Escape.

**`useOneShotStream`** · `src/frontend/components/content/AssistantChat.tsx:99-116` · function · ×2 files · ×2 uses

```tsx
export function useOneShotStream(model: string)
```

One streamed reply to a single question; when it fails, `text` keeps what arrived.

**`useOpenItem`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:153-155` · function · ×2 files · ×2 uses

```tsx
export function useOpenItem(): (item: WorkspaceItem, inNewTab?: boolean) => void
```

Shows an item in the tabs, for the content of a view.

**`usePathTree`** · `src/frontend/components/ui/file-tree/useFileTree.ts:62-82` · function · ×2 files · ×2 uses

```ts
export function usePathTree(storageKey?: string): FileBranchController & { expanded: ReadonlySet<string> }
```

Open folders by path: all start collapsed, and collapsing one collapses what lies in it. With `storageKey` they are remembered on this device.

**`useSidebarTakeover`** · `src/frontend/components/ui/SidebarTakeover.tsx:77-104` · function · ×2 files · ×2 uses

```tsx
export function useSidebarTakeover(view: RefObject<HTMLElement | null>, isInFront: boolean, holds: SidebarClaim["holds"], onClose?: () => void, reservedWidth = 0): SidebarClaim | null
```

Claims the sidebar while `view` is on screen and `isInFront`; null where the app has none. With `onClose` (keep it stable) shutting the sidebar on the view's content closes the view.

**`useSidebarView`** · `src/frontend/components/ui/snap-view/SidebarView.tsx:22-24` · function · ×2 files · ×2 uses

```tsx
export function useSidebarView(): OpenView | null
```

The view docked in the left sidebar, null without one.

**`withBlockBelow`** · `src/frontend/components/content/markdown/insertBlock.ts:6-11` · function · ×2 files · ×2 uses

```ts
export function withBlockBelow(source: string, cursor: number | null, block: string): string
```

`source` with `block` below the line of `cursor`, or at the end without one and while it is in the YAML header, which must stay first.

**`BARLESS_CLASS`** · `src/frontend/components/ui/center.ts:47` · constant · ×1 files · ×2 uses

```ts
export const BARLESS_CLASS
```

Hides a bar of such a view. Touch keeps it: it has no key to close the view with.

**`BARRIER_PAD`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:36` · constant · ×1 files · ×2 uses

```tsx
export const BARRIER_PAD
```

**`BarButton`** · `src/frontend/components/ui/snap-view/SnapBar.tsx:11-17` · function · ×1 files · ×1 uses

```tsx
export function BarButton({ icon: Icon, label, onClick, isPressed }: { icon: LucideIcon; label: string; onClick: () => void; isPressed?: boolean })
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

Defined in [`src/frontend/components/ui/ComposerMicButton.tsx`](components/ui/ComposerMicButton.tsx.md#interface-COMPOSER_ICON_BUTTON)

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

**`CenterCard`** · `src/frontend/components/ui/CenterCard.tsx:32-65` · function · ×1 files · ×2 uses

```tsx
export function CenterCard({ label, isOpen, onShut, children }: { label: string; isOpen: boolean; onShut: () => void; children: ReactNode })
```

`children` over the surface before it, a sibling with `CENTER_SURFACE_CLASS`. Unmount it on `onShut`, not when it closes.

**`Composer`** · `src/frontend/components/ui/Composer.tsx:27-75` · function · ×1 files · ×2 uses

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

**`ComposerEditor`** · `src/frontend/components/ui/ComposerEditor.tsx:62-147` · constant · ×1 files · ×1 uses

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

**`DEFAULT_DRAG_KIND`** · `src/frontend/components/ui/file-tree/FileTree.tsx:123` · constant · ×1 files · ×1 uses

```tsx
export const DEFAULT_DRAG_KIND
```

**`DataTableColumn`** · `src/frontend/components/ui/DataTable.tsx:11-17` · interface · ×1 files · ×2 uses

```tsx
export interface DataTableColumn<R extends Row = Row>
```

Plugins written by users pass these props and columns: add, never rename

**`DiagramConnection`** · `src/frontend/components/diagram/useConnectionRoutes.ts:11-17` · interface · ×1 files · ×3 uses

```ts
export interface DiagramConnection
```

**`DiagramDetail`** · `src/frontend/components/diagram/useDiagramDetail.ts:9` · type · ×1 files · ×3 uses

```ts
export type DiagramDetail
```

- `full`: text at its normal size is readable
- `compact`: only a title and one or two marks stay readable
- `minimal`: no text is readable, show a state mark or colour only

**`DiagramDetails`** · `src/frontend/components/diagram/DiagramDetails.tsx:72-118` · function · ×1 files · ×2 uses

```tsx
export function DiagramDetails({ children, details, title, actions, onClose, label }: DiagramDetailsProps): ReactElement
```

Lays a diagram out with the details of what is selected; fills its parent's box.

**`DrawnPaths`** · `src/frontend/components/diagram/DiagramShapes.tsx:32-46` · function · ×1 files · ×1 uses

```tsx
export function DrawnPaths({ paths, color }: { paths: readonly DrawnPath[]; color: DiagramColor })
```

**`EDITOR_INPUT_CLASS`** · `src/frontend/components/ui/EditorPage.tsx:9` · constant · ×1 files · ×4 uses

```tsx
export const EDITOR_INPUT_CLASS
```

**`EDITOR_TITLE_CLASS`** · `src/frontend/components/ui/EditorPage.tsx:10` · constant · ×1 files · ×1 uses

```tsx
export const EDITOR_TITLE_CLASS
```

**`FALLBACK_SIZE`** · `src/frontend/components/diagram/nestedNodes.ts:7` · constant · ×1 files · ×1 uses

```ts
export const FALLBACK_SIZE
```

The size of a card not measured yet.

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

**`InSnapBar`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:141-144` · function · ×1 files · ×2 uses

```tsx
export function InSnapBar({ id, children }: { id: string; children: ReactNode })
```

Renders `children` into the bar of the frame view `id` lies in, nothing while it has none.

**`LazyPdfPages`** · `src/frontend/components/content/LazyPdfViewer.tsx:28-31` · constant · ×1 files · ×1 uses

```tsx
export const LazyPdfPages
```

**`Ledge`** · `src/frontend/components/ui/snap-view/Ledge.tsx:26-71` · function · ×1 files · ×1 uses

```tsx
export function Ledge({ place, noun, onMove }: LedgeProps)
```

Its host is positioned and as wide as the view.

**`ListRowProps`** · `src/frontend/components/ui/ListRow.tsx:19-38` · interface · ×1 files · ×1 uses

```tsx
export interface ListRowProps
```

**`MAX_ZOOM`** · `src/frontend/components/diagram/useSurfaceCamera.ts:18` · constant · ×1 files · ×2 uses

```ts
export const MAX_ZOOM
```

**`MIN_ZOOM`** · `src/frontend/components/diagram/useSurfaceCamera.ts:17` · constant · ×1 files · ×2 uses

```ts
export const MIN_ZOOM
```

The zoom range at a host scale of 1.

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

**`NestableCard`** · `src/frontend/components/diagram/nestedNodes.ts:9-17` · interface · ×1 files · ×2 uses

```ts
export interface NestableCard
```

**`OVER_CENTER_CLASS`** · `src/frontend/components/ui/CenterCard.tsx:14` · constant · ×1 files · ×1 uses

```tsx
export const OVER_CENTER_CLASS
```

**`OpenItemProvider`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:150` · constant · ×1 files · ×2 uses

```tsx
export const OpenItemProvider
```

Lets `useOpenItem` work in the tabs and the app's sidebar.

**`Outline`** · `src/frontend/components/content/markdown/Outline.tsx:28-55` · function · ×1 files · ×1 uses

```tsx
export function Outline({ root }: { root: RefObject<HTMLDivElement | null> })
```

**`PAGE_CLASS`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:40` · constant · ×1 files · ×1 uses

```tsx
export const PAGE_CLASS
```

**`PAGE_GAP`** · `src/frontend/components/content/pdf/pdfLayout.ts:10` · constant · ×1 files · ×1 uses

```ts
export const PAGE_GAP
```

Px between two pages.

**`PAGE_GUTTER`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:38` · constant · ×1 files · ×1 uses

```tsx
export const PAGE_GUTTER
```

**`PDF_OPTIONS`** · `src/frontend/components/content/pdf/pdfjsWorker.ts:9` · constant · ×1 files · ×1 uses

```ts
export const PDF_OPTIONS
```

`options` of every react-pdf `Document`: one object, since a changed identity reloads the document.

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

**`PassageActions`** · `src/frontend/components/content/passages/PassageActions.tsx:20-34` · function · ×1 files · ×1 uses

```tsx
export function PassageActions({ bounds, onAsk, onComment }: { bounds: DOMRect; onAsk?: () => void; onComment?: () => void })
```

**`PdfViewer`** · `src/frontend/components/content/PdfViewer.tsx:47-419` · function · ×1 files · ×2 uses

```tsx
export function PdfViewer({
  url,
  onPageAspect,
  initialPage = 1,
  onPageChange,
  topInset = 0,
  renderPageOverlay,
  onScrollerChange,
  documentKey,
  onPageRenderSettled,
  onLoadFailed,
  pageBox,
  onPageDoubleClick,
  reveal,
}: {
  /** Must name bytes that never change: the file loads in ranges, and those of two builds mix into an invalid PDF. */
  url: string
  /** Gets the first page's height / width. */
  onPageAspect?: (ratio: number) => void
  initialPage?: number
  onPageChange?: (page: number) => void
  /** Px of the viewer under a floating bar: pages start below it and scroll on underneath. */
  topInset?: number
  /** Draws over each page, unclipped. `pageWidth` is the rendered width in px. */
  renderPageOverlay?: (page: number, pageWidth: number, pageCount: number) => ReactNode
  onScrollerChange?: (scroller: HTMLDivElement | null) => void
  /** A new `url` under the same key replaces the shown pages once its own have drawn, and keeps zoom and scroll position. */
  documentKey?: string
  /** Gets the shown url each time one of its pages finished drawing, or failed to, and when a new url swaps in. */
  onPageRenderSettled?: (url: string) => void
  /** Gets a url whose document did not load. */
  onLoadFailed?: (url: string) => void
  pageBox?: PdfPageBox
  /** Gets the spot in PDF points from the page's top-left corner, and the word selected there or else nearest to it. */
  onPageDoubleClick?: (page: number, x: number, y: number, word: PdfWord) => void
  /** Scrolls to its spot once the document has laid out, and marks it briefly. */
  reveal?: PdfReveal
})
```

Shows a PDF's pages in a scroller with zoom controls. A new `url` starts over, unless `documentKey` stays the same.

**`PickerRowState`** · `src/frontend/components/ui/CommandPicker.tsx:33` · type · ×1 files · ×1 uses

```tsx
export type PickerRowState
```

Whether a picker shows every row of its query. After a failed search it may still show rows found without it.

**`PreviewControls`** · `src/frontend/components/ui/CommandPicker.tsx:194-197` · function · ×1 files · ×2 uses

```tsx
export function PreviewControls({ children }: { children: ReactNode })
```

The clickable part of a picker's preview: a press on it keeps the picker open and its search focused.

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

**`SaveAsModal`** · `src/frontend/components/ui/SaveAsModal.tsx:22-53` · function · ×1 files · ×1 uses

```tsx
export function SaveAsModal({ open, onClose, onSave, title = "Save Chat", icon = Save, error }: SaveAsModalProps)
```

**`SendStopButton`** · `src/frontend/components/content/AssistantChat.tsx:118-136` · function · ×1 files · ×1 uses

```tsx
export function SendStopButton({ isStreaming, onStop, onSend, disabled, sendLabel = "Send to assistant", className, iconClassName }: {
  isStreaming: boolean
  onStop: () => void
  onSend: () => void
  disabled: boolean
  sendLabel?: string
  className: string
  iconClassName: string
})
```

**`SidebarHead`** · `src/frontend/components/ui/snap-view/SidebarView.tsx:27-49` · function · ×1 files · ×1 uses

```tsx
export function SidebarHead({ hasTools, onCollapse }: { hasTools: boolean; onCollapse: () => void })
```

The sidebar's top row. Dragging it takes a docked tool out.

**`SidebarTakeoverSlot`** · `src/frontend/components/ui/SidebarTakeover.tsx:119-126` · function · ×1 files · ×1 uses

```tsx
export function SidebarTakeoverSlot({ host }: { host: HTMLElement })
```

**`SidebarView`** · `src/frontend/components/ui/snap-view/SidebarView.tsx:52-82` · function · ×1 files · ×1 uses

```tsx
export function SidebarView({ view, onCollapse }: { view: OpenView; onCollapse: () => void })
```

`view` filling the left sidebar: one with a ledge has just that, any other that is no tool a bar with a button for `onCollapse`.

**`SnapContentLayer`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:158-169` · function · ×1 files · ×1 uses

```tsx
export function SnapContentLayer({ onOpenItem = openNothing }: { onOpenItem?: (item: WorkspaceItem, inNewTab?: boolean) => void })
```

The content of every open view, and of a closed stage until it slid away. Render it once, inside the providers the views need.

**`SnapControls`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:126-138` · function · ×1 files · ×1 uses

```tsx
export function SnapControls({ id }: { id: string })
```

Where a frame's bar shows the controls of view `id`.

**`SnapParams`** · `src/frontend/components/ui/snap-view/openViews.ts:10-17` · interface · ×1 files · ×2 uses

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

**`StatusCard`** · `src/frontend/components/ui/ListRow.tsx:73-75` · function · ×1 files · ×4 uses

```tsx
export function StatusCard({ name, className, children }: { name: string; className?: string; children: ReactNode })
```

The card around a `StatusCardHead` and what belongs below it.

**`SubmitKey`** · `src/frontend/components/ui/ComposerEditor.tsx:40` · type · ×1 files · ×2 uses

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

**`TopBarTransparent`** · `src/frontend/components/ui/top-bar/TopBar.tsx:214-216` · function · ×1 files · ×11 uses

```tsx
export function TopBarTransparent({ children, ref, fitIgnore = false }: { children?: ReactNode; ref?: Ref<HTMLDivElement>; fitIgnore?: boolean })
```

Holds icon buttons without a backing, hidden when empty. With `fitIgnore` an adaptive bar does not count its room, for a control invisible until hovered: a narrow bar drops it.

**`TreeActionButton`** · `src/frontend/components/ui/file-tree/FileTree.tsx:144-155` · function · ×1 files · ×4 uses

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

**`anchorOfLines`** · `src/frontend/components/content/passages/passage.ts:94-101` · function · ×1 files · ×1 uses

```ts
export function anchorOfLines(text: string, { start, end }: LineRange): PassageAnchor | null
```

The whole lines `start` to `end` of `text`, null when it has none such or they are blank.

**`blocksShownBy`** · `src/frontend/components/content/markdown/sourceBlocks.ts:54-59` · function · ×1 files · ×1 uses

```ts
export function blocksShownBy(elements: readonly Element[], source: string): readonly SourceBlock[] | null
```

The blocks of `source`, or null when they are not one to one what `elements` show.

**`centerCardClass`** · `src/frontend/components/ui/CenterCard.tsx:17-21` · function · ×1 files · ×1 uses

```tsx
export function centerCardClass({ isOver, isLaidOver, isOpen }: { isOver: boolean; isLaidOver: boolean; isOpen: boolean }): string
```

Place of a card that is or was over the center, and what it does to the surface beneath.

**`clearComments`** · `src/frontend/components/content/passages/commentStore.ts:78-80` · function · ×1 files · ×1 uses

```ts
export function clearComments(recipient: string)
```

**`closePagesOverCompanion`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:189-199` · function · ×1 files · ×1 uses

```ts
export function closePagesOverCompanion(): boolean
```

Close what was opened from the mode over its companion. Tells whether there was anything.

**`closeViewsOfTab`** · `src/frontend/components/ui/snap-view/openViews.ts:285-288` · function · ×1 files · ×1 uses

```ts
export function closeViewsOfTab(tabId: string)
```

For a tab the user closes: closes the views docked in it and its own one.

**`dockView`** · `src/frontend/components/ui/snap-view/openViews.ts:171-177` · function · ×1 files · ×1 uses

```ts
export function dockView(id: string, dock: string, { isCovering = false } = {})
```

Show the open view in front in the side panel of tab `dock`, or in the left sidebar (`SIDEBAR_DOCK`), whose view before it floats again or, with `isCovering`, returns once this one leaves.

**`findView`** · `src/frontend/components/ui/snap-view/openViews.ts:114-116` · function · ×1 files · ×1 uses

```ts
export function findView(kind: string, { path, projectSlug }: SnapParams): OpenView | undefined
```

The open view of `kind` that shows `params`.

**`floatView`** · `src/frontend/components/ui/snap-view/openViews.ts:165-168` · function · ×1 files · ×2 uses

```ts
export function floatView(id: string, rect?: SnapRect): string
```

Show the open view as a window on top, at `rect` or its last place. Returns its id.

**`followAnchorLink`** · `src/frontend/components/content/markdown/anchors.ts:53-61` · function · ×1 files · ×1 uses

```ts
export function followAnchorLink(event: MouseEvent<Element>): boolean
```

Click handler of a root: jumps to what the clicked link names inside it, false when it names nothing there.

**`holdsWordsOf`** · `src/frontend/components/content/passages/passage.ts:108-113` · function · ×1 files · ×1 uses

```ts
export function holdsWordsOf(source: string, shown: string): boolean
```

Whether `source` can be what `shown` was made from, judged by the words they share. False with too few words to tell by.

**`isCoveredInSidebar`** · `src/frontend/components/ui/snap-view/openViews.ts:57-59` · function · ×1 files · ×1 uses

```ts
export function isCoveredInSidebar(view: OpenView): boolean
```

Whether a tool took the view's place in the left sidebar.

**`isGliding`** · `src/frontend/components/ui/center.ts:74` · constant · ×1 files · ×2 uses

```ts
export const isGliding
```

While parts glide to new places the sidebars take their widths at once: easing too, they would move the places the parts head for.

**`isInWindow`** · `src/frontend/components/ui/snap-view/ModeKeys.tsx:17-21` · function · ×1 files · ×1 uses

```tsx
export function isInWindow(target: EventTarget | null): boolean
```

Whether `target` lies in a floating window, whose Escape is its own.

**`isModeOpen`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:186` · constant · ×1 files · ×1 uses

```ts
export const isModeOpen
```

**`lastModeRepo`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:79` · constant · ×1 files · ×1 uses

```ts
export const lastModeRepo
```

The checkout a mode was last opened for, null before the first.

**`leaveMode`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:202-211` · function · ×1 files · ×3 uses

```ts
export function leaveMode(): boolean
```

Close the mode of the tab in front with all it opened, and put the sidebar back. Tells whether there was one.

**`linesOf`** · `src/frontend/components/content/passages/passage.ts:115-119` · function · ×1 files · ×1 uses

```ts
export function linesOf(text: string, from: number, to: number): LineRange
```

**`locate`** · `src/frontend/components/content/passages/passage.ts:75-91` · function · ×1 files · ×1 uses

```ts
export function locate(text: string, { quote, before, after, at, hash }: PassageAnchor, currentHash = textHash(text)): number | null
```

Where `text`, whose hash is `currentHash`, holds the passage now, null when it is gone or no single place fits best.

**`modeRepo`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:76` · constant · ×1 files · ×2 uses

```ts
export const modeRepo
```

`useModeRepo` outside of rendering.

**`moveComments`** · `src/frontend/components/content/passages/commentStore.ts:82-87` · function · ×1 files · ×1 uses

```ts
export function moveComments(from: string, to: string)
```

**`offerLostText`** · `src/frontend/components/ui/ReplacedTexts.tsx:26-28` · function · ×1 files · ×2 uses

```tsx
export function offerLostText(path: string, text: string, reason: LossReason): void
```

Tell the user why the file at `path` lacks their `text`. A blank `text` shows the message alone.

**`offerReplacedText`** · `src/frontend/components/ui/ReplacedTexts.tsx:42-47` · function · ×1 files · ×2 uses

```tsx
export function offerReplacedText(path: string, mine: string, theirs: string): boolean
```

Show what of `mine` the text `theirs` replaced in the file at `path`. False when that is no text, e.g. for removed lines.

**`openView`** · `src/frontend/components/ui/snap-view/openViews.ts:131-141` · function · ×1 files · ×1 uses

```ts
export function openView(kind: string, params: SnapParams, rect?: SnapRect): string
```

Show a view of `kind` as a window on top, wherever it was open before; `rect` places it. An open one takes over the `repo` given. Returns its id.

**`pdfSpotsOf`** · `src/frontend/components/content/pdf/pdfPassages.ts:52-60` · function · ×1 files · ×1 uses

```ts
export function pdfSpotsOf(range: Range): PdfSpot[]
```

The first and the last word of `range`, none when it lies outside the pages.

**`preloadPdfViewer`** · `src/frontend/components/content/LazyPdfViewer.tsx:22-26` · function · ×1 files · ×1 uses

```tsx
export function preloadPdfViewer(): void
```

Loads the viewer's code and fills the HTTP cache with pdf.js's worker. What fails here is loaded again by the viewer.

**`readPageAspects`** · `src/frontend/components/content/pdf/pdfLayout.ts:35-37` · function · ×1 files · ×1 uses

```ts
export async function readPageAspects(pdf: PdfDocument, fallback: number): Promise<number[]>
```

Every page's height / width, `fallback` for pages that fail to load.

**`reconcile`** · `src/frontend/components/diagram/nestedNodes.ts:75-86` · function · ×1 files · ×2 uses

```ts
export function reconcile<T extends { id: string }>(current: T[], next: T[]): T[]
```

The `next` items with the selection, measurements and drags of the `current` ones; an item being dragged stays as it is.

**`relocateComments`** · `src/frontend/components/content/passages/commentStore.ts:105-117` · function · ×1 files · ×2 uses

```ts
export function relocateComments(relocated: (path: string) => string)
```

Lets waiting comments follow their files: `relocated` answers a path's new one, or the same path.

**`relocateViewProject`** · `src/frontend/components/ui/snap-view/openViews.ts:291-297` · function · ×1 files · ×1 uses

```ts
export function relocateViewProject(oldSlug: string, newSlug: string)
```

Point the views of project `oldSlug` at `newSlug`, also where the slug is part of the path.

**`returnClosedView`** · `src/frontend/components/ui/snap-view/openViews.ts:273-276` · function · ×1 files · ×2 uses

```ts
export function returnClosedView(owner: string)
```

Give tab `owner` its own view back when that was closed; one still in a window or panel stays there.

**`returnToDefaultView`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:238-241` · function · ×1 files · ×1 uses

```ts
export function returnToDefaultView()
```

After the last thing over the tab's chat closed: put the side panel away, its tabs stay. With a view left in the sidebar nothing happens.

**`selectionToMarkdown`** · `src/frontend/components/content/markdown/selectionToMarkdown.ts:136-145` · function · ×1 files · ×1 uses

```ts
export function selectionToMarkdown(selection: Selection, root: HTMLElement): string | null
```

Markdown for the current selection inside `root`, or null when nothing is selected.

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

**`sidebarToolKinds`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:68-70` · function · ×1 files · ×1 uses

```ts
export function sidebarToolKinds(): SnapViewKind[]
```

The kinds with a `sidebarTool`, in the order of their buttons.

**`sourcePlaceOf`** · `src/frontend/components/content/passages/sourceLines.ts:32-50` · function · ×1 files · ×1 uses

```ts
export function sourcePlaceOf(markdownRoot: HTMLElement, source: string, range: Range): SourcePlace | null
```

Where `source` holds the text of `range`, null when the rendered blocks cannot be matched to it.
A passage not found inside its blocks (a formula, an entity) gets the place of the whole blocks.

**`stepOutOfMode`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:233-235` · function · ×1 files · ×1 uses

```ts
export function stepOutOfMode(): boolean
```

Close the innermost thing over the tab's chat: pages beside a stage, what covers the chat, the pages of its mode, then the mode. Tells whether there was one.

**`stepOutOfTab`** · `src/frontend/components/ui/snap-view/content.ts:14` · constant · ×1 files · ×2 uses

```ts
export const stepOutOfTab
```

One step out of what the tab in front shows, null when it shows its chat alone. Escape takes it once no mode is open.

**`stretched`** · `src/frontend/components/ui/center.ts:69-71` · function · ×1 files · ×2 uses

```ts
export function stretched(pulledPx: number): number
```

How far the rubber band gives way to a pull: easily at first, then ever less.

**`takeComments`** · `src/frontend/components/content/passages/commentStore.ts:65-69` · function · ×1 files · ×1 uses

```ts
export function takeComments(recipient: string): { comments: readonly PassageComment[]; restore: () => void }
```

Takes every comment of `recipient`; `restore` puts them back before those written since.

**`uncoverCenter`** · `src/frontend/components/ui/center.ts:50-56` · function · ×1 files · ×1 uses

```ts
export function uncoverCenter({ isCenteredKept = false } = {}): boolean
```

Bring the center back into view, with `isCenteredKept` not from under a centered tab. Tells whether it was covered.

**`uncoverTab`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:230` · constant · ×1 files · ×1 uses

```ts
export const uncoverTab
```

Close what covers the whole tab in front. Tells whether there was anything.

**`updateComment`** · `src/frontend/components/content/passages/commentStore.ts:50-52` · function · ×1 files · ×2 uses

```ts
export function updateComment(recipient: string, id: string, change: Partial<Omit<PassageComment, "id">>)
```

**`useColumnWidth`** · `src/frontend/components/ui/columnResize.tsx:18-43` · function · ×1 files · ×1 uses

```tsx
export function useColumnWidth(): { width: number; startResize: ResizeStart }
```

The width shared by every `[data-chat-column]` box, at most that of its parent.
`startResize` goes on an edge's `onPointerDown`; both sides move equally.

**`useConnectionRoutes`** · `src/frontend/components/diagram/useConnectionRoutes.ts:208-232` · function · ×1 files · ×1 uses

```ts
export function useConnectionRoutes(nodes: readonly RoutableNode[], connections: readonly DiagramConnection[]): ConnectionRoutes
```

Where the connections between the live flow nodes run; `nodes` has parents before their children.
Until a new route arrives, a connection keeps its last one, stretched after its cards.

**`useFrameRoutes`** · `src/frontend/components/diagram/useConnectionRoutes.ts:301-334` · function · ×1 files · ×1 uses

```ts
export function useFrameRoutes(cards: readonly NestableCard[], connections: readonly DiagramConnection[], framePadding: number): Routes
```

Routes for connections from left to right between cards of the same frame, by connection id in absolute coordinates.

- Connections to one card end in a shared trunk
- Until a route arrives, a connection steps around the cards
- `framePadding`: the free space above and below a frame's contents, which its routes may use but not leave

**`useFrontContent`** · `src/frontend/components/ui/snap-view/content.ts:38-45` · function · ×1 files · ×1 uses

```ts
export function useFrontContent(kinds: readonly string[]): OpenView | null
```

The view of one of `kinds` that came to the front last, one on screen before a covered one; null without any.

**`useIsInSidebar`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:95-97` · function · ×1 files · ×1 uses

```ts
export function useIsInSidebar(id: string): boolean
```

**`useLaidOver`** · `src/frontend/components/ui/CenterCard.tsx:24-29` · function · ×1 files · ×1 uses

```tsx
export function useLaidOver(isOver: boolean, isOpen: boolean): { isLaidOver: boolean; onShut: () => void }
```

Whether a card lies over the center: until it slid off, so that the surface beneath is not laid out anew on the way. `onShut` ends it.

**`useModeRepo`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:82-84` · function · ×1 files · ×1 uses

```ts
export function useModeRepo(kind: string): string | null
```

The checkout the tool `kind` in the sidebar was opened for, null when it follows the session in front.

**`useOffersSidebar`** · `src/frontend/components/ui/SidebarTakeover.tsx:53-58` · function · ×1 files · ×1 uses

```tsx
export function useOffersSidebar()
```

Makes the sidebar claimable while the calling component, which draws it, is mounted.

**`useReportCovered`** · `src/frontend/components/ui/snap-view/content.ts:48-54` · function · ×1 files · ×1 uses

```ts
export function useReportCovered(id: string, isCovered: boolean)
```

Reports from a side panel whether something covers the view `id` docked in it.

**`useShownModeKind`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:87-89` · function · ×1 files · ×1 uses

```ts
export function useShownModeKind(): string | null
```

The mode in the sidebar, null without one.

**`useUnchangedItems`** · `src/frontend/components/diagram/useUnchangedItems.ts:60-63` · function · ×1 files · ×2 uses

```ts
export function useUnchangedItems<T extends Item>(items: T[]): T[]
```

The given items, as the objects of the render before where their content is the same; so too the list and the parts of a changed item.

**`viewTabItem`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:56-60` · function · ×1 files · ×1 uses

```ts
export function viewTabItem(definition: SnapViewKind, params: SnapParams): WorkspaceItem | null
```

What a tab shows for the view, null for one only its own tab renders.

**`watchOpenViews`** · `src/frontend/components/ui/snap-view/openViews.ts:315-333` · function · ×1 files · ×1 uses

```ts
export function watchOpenViews({ projectOf, showsFile }: { projectOf: (path: string, current: string | null) => string | null; showsFile: (view: OpenView) => boolean }): () => void
```

Bring back the views open before a reload and follow renamed and deleted files until the returned function runs.

- `projectOf` names the project of a file after its move
- `showsFile` tells whether a view's path is a file's, unlike e.g. a plugin's name

**`wholeWords`** · `src/frontend/components/content/passages/shownText.ts:65-72` · function · ×1 files · ×1 uses

```ts
export function wholeWords(range: Range): Range
```

`range` with the words it begins and ends in taken whole.

**`zoomedAt`** · `src/frontend/components/diagram/useSurfaceCamera.ts:64-67` · function · ×1 files · ×1 uses

```ts
export function zoomedAt(viewport: Viewport, zoom: number, anchor: Point): Viewport
```

The viewport at another zoom that keeps what lies at `anchor`, a point of the box, in place.
