# `src/frontend/components`

Building blocks shared by all screens of the web app: general interface parts, content viewers and diagram parts.

Desktop screens, the phone UI and shared-link pages all use these components, so a control or document drawn with them looks and behaves the same on each. Some content goes around them: a shared file other than a canvas is drawn by the browser itself, and the phone has a message field of its own. Most parts serve several features, a few just one, and none imports a feature: usually the feature supplies the data and reacts to callbacks, while a few parts, such as the connection status, read app-wide state themselves.

The parts divide by what they show. `ui/` holds the controls and frames around content, such as buttons, dialogs, pickers, sidebars and the message editor; `content/` shows the content itself, such as markdown, PDFs, charts and untrusted HTML; `diagram/` holds shared parts of diagrams of nested, connected cards, such as the nesting of cards, the routes of connections and the camera. Inside `ui/`, larger parts are layered on smaller ones, so a change to a shared base such as the modal backdrop or the pill popover reaches the dialogs or pickers built on it.

## Boundaries

- Of the frontend's own code, imports only its contexts, hooks, `lib` and the chat-ui package, never a feature or an app page
- Any feature, app page or phone screen of the frontend may use it

## Where to change

- Change how markdown or formulas are rendered or edited in place: `src/frontend/components/content/LaTeXMarkdown.tsx`, `src/frontend/components/content/markdown`
- Change PDF page rendering, zoom or jumping to a spot: `src/frontend/components/content/PdfViewer.tsx`, `src/frontend/components/content/pdf`
- Change where dialogs and floating windows are centered or how they close: `src/frontend/components/ui/ContentArea.tsx`, `src/frontend/components/ui/Dialog.tsx`, `src/frontend/components/ui/FloatingWindow.tsx`, `src/frontend/components/ui/ModalBackdrop.tsx`
- Change how the searchable pickers open, filter or preview entries: `src/frontend/components/ui/CommandPicker.tsx`, `src/frontend/components/ui/PillPopover.tsx`
- Change the background shades of nested cards and columns: `src/frontend/components/ui/ElevatedContainer.tsx`
- Change the indentation, guide lines or row look of trees: `src/frontend/components/ui/TreeGuides.tsx`, `src/frontend/components/ui/file-tree`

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
| [`ErrorText`](components/ui/ErrorText.tsx.md#interface-ErrorText) | function | ×94 | ×296 | Small alert paragraph for an error message, nothing when there is none. | `src/frontend/components/ui/ErrorText.tsx:5-8` |
| [`LaTeXMarkdown`](components/content/LaTeXMarkdown.tsx.md#interface-LaTeXMarkdown) | constant | ×44 | ×74 | Render markdown with KaTeX math, diagrams and optional editing via `onContentChange`. | `src/frontend/components/content/LaTeXMarkdown.tsx:13-18` |
| [`IconButton`](components/ui/IconButton.tsx.md#interface-IconButton) | function | ×31 | ×62 | Small square icon button: quiet ink, a hover fill, a keyboard focus ring and a dimmed disabled state. | `src/frontend/components/ui/IconButton.tsx:20-31` |
| [`StatusDot`](components/ui/StatusDot.tsx.md#interface-StatusDot) | function | ×30 | ×39 | Small state dot: faint when nothing runs, pulsing blue while something works, solid ink when it waits on the user,… | `src/frontend/components/ui/StatusDot.tsx:52-84` |
| [`LoadingPlaceholder`](components/ui/DocumentLoadState.tsx.md#interface-LoadingPlaceholder) | function | ×29 | ×38 | Placeholder while a document loads; its data attribute tells the app shell's performance record that content is still… | `src/frontend/components/ui/DocumentLoadState.tsx:23-27` |
| [`FloatingWindow`](components/ui/FloatingWindow.tsx.md#interface-FloatingWindow) | function | ×16 | ×34 | Modal overlay with a panel centered in the app window. Backdrop click and Escape call `onClose`. | `src/frontend/components/ui/FloatingWindow.tsx:175-177` |
| [`StatusTone`](components/ui/StatusDot.tsx.md#interface-StatusTone) | type | ×12 | ×15 |  | `src/frontend/components/ui/StatusDot.tsx:6` |
| [`StyledSelect`](components/ui/StyledSelect.tsx.md#interface-StyledSelect) | function | ×12 | ×15 | Custom listbox with arrow, Home, and End key navigation. Arrows change the value directly, so the list need not be open. | `src/frontend/components/ui/StyledSelect.tsx:27-77` |
| [`LoadFailure`](components/ui/DocumentLoadState.tsx.md#interface-LoadFailure) | function | ×11 | ×13 | Load error with a Retry button. | `src/frontend/components/ui/DocumentLoadState.tsx:8-20` |
| [`ViewSwitch`](components/ui/ViewSwitch.tsx.md#interface-ViewSwitch) | function | ×10 | ×15 | A segmented switch: one `aria-pressed` button per option, the one matching `value` styled `activeClass`. | `src/frontend/components/ui/ViewSwitch.tsx:11-36` |
| [`Disclosure`](components/ui/Disclosure.tsx.md#interface-Disclosure) | function | ×9 | ×28 | A row that opens and closes the content below it: a chevron that turns, `aria-expanded`, a keyboard focus ring. The… | `src/frontend/components/ui/Disclosure.tsx:52-91` |
| [`FileLinks`](components/content/markdown/loadRenderer.ts.md#interface-FileLinks) | re-export | ×9 | ×17 | from src/frontend/components/content/markdown/loadRenderer.ts | `src/frontend/components/content/LaTeXMarkdown.tsx:10` |
| [`FileLinks`](components/content/markdown/loadRenderer.ts.md#interface-FileLinks) | interface | ×9 | ×17 | Local file links of an agent answer: relative ones resolve against `base`, `open` shows the absolute path. | `src/frontend/components/content/markdown/loadRenderer.ts:7-11` |
| [`PlotElement`](components/content/PlotElement.tsx.md#interface-PlotElement) | constant | ×9 | ×11 | Renders a figure a plot tool produced. Theme values remain defaults the model can override; dimensions and hover… | `src/frontend/components/content/PlotElement.tsx:104-261` |
| [`defineSnapView`](components/ui/snap-view/defineSnapView.ts.md#interface-defineSnapView) | function | ×9 | ×19 |  | `src/frontend/components/ui/snap-view/defineSnapView.ts:37-40` |
| [`InTopBar`](components/ui/top-bar/TopBarSlots.tsx.md#interface-InTopBar) | function | ×8 | ×26 | Renders `children` into the `name` slot, or nothing while that slot is not mounted. | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:53-56` |
| [`InlineConfirm`](components/ui/InlineConfirm.tsx.md#interface-InlineConfirm) | function | ×8 | ×10 | One-line yes/no question: Enter on the question answers yes, Escape no, both answers are also buttons. | `src/frontend/components/ui/InlineConfirm.tsx:12-34` |
| [`LIBRARY_CLASS`](components/ui/Library.tsx.md#interface-LIBRARY_CLASS) | constant | ×8 | ×8 | The box around a library: the container its parts measure themselves by, on the sidebar's surface also in a window,… | `src/frontend/components/ui/Library.tsx:13` |
| [`MenuPopover`](components/ui/MenuPopover.tsx.md#interface-MenuPopover) | function | ×8 | ×16 | A trigger and its popover menu inside one `relative` wrapper, closed by an outside press or Escape, which puts the… | `src/frontend/components/ui/MenuPopover.tsx:99-145` |
| [`PRIMARY_BUTTON_CLASS`](components/ui/controlClasses.ts.md#interface-PRIMARY_BUTTON_CLASS) | constant | ×7 | ×8 |  | `src/frontend/components/ui/controlClasses.ts:5` |
| [`navigateView`](components/ui/snap-view/openViews.ts.md#interface-navigateView) | function | ×7 | ×9 | Point the view at something else of its kind; its content stays mounted. | `src/frontend/components/ui/snap-view/openViews.ts:171-175` |
| [`showContent`](components/ui/snap-view/content.ts.md#interface-showContent) | function | ×7 | ×11 | Show `path` of `kind` beside the tab in front, in place of what an overview opened there before. Returns the view's id. | `src/frontend/components/ui/snap-view/content.ts:16-18` |
| [`AskProps`](components/content/passages/Passages.tsx.md#interface-AskProps) | interface | ×6 | ×7 | What an ask surface draws at the passage, `AskCard` with its own way to an answer. | `src/frontend/components/content/passages/Passages.tsx:34` |
| [`Collapse`](components/ui/Collapse.tsx.md#interface-Collapse) | function | ×6 | ×12 | Content that eases open and shut (height and opacity) while `open` flips, and renders nothing while closed. Content… | `src/frontend/components/ui/Collapse.tsx:18-38` |
| [`CommandPicker`](components/ui/CommandPicker.tsx.md#interface-CommandPicker) | function | ×6 | ×6 | Picker behind a pill trigger: the list opens at the trigger, the preview floats over the page. See `PickerList` for the… | `src/frontend/components/ui/CommandPicker.tsx:449-480` |
| [`ErrorBoundary`](components/ui/ErrorBoundary.tsx.md#interface-ErrorBoundary) | class | ×6 | ×14 | Catches a render error in its subtree and shows a quiet fallback: the message and a button that remounts the children. | `src/frontend/components/ui/ErrorBoundary.tsx:16-46` |
| [`FileTreeItem`](components/ui/file-tree/FileTree.tsx.md#interface-FileTreeItem) | interface | ×6 | ×26 |  | `src/frontend/components/ui/file-tree/FileTree.tsx:44-101` |
| [`Passages`](components/content/passages/Passages.tsx.md#interface-Passages) | function | ×6 | ×6 |  | `src/frontend/components/content/passages/Passages.tsx:68-183` |
| [`PillTabs`](components/ui/PillTabs.tsx.md#interface-PillTabs) | function | ×6 | ×6 | A row of rounded pill buttons choosing one of `options`. | `src/frontend/components/ui/PillTabs.tsx:49-116` |
| [`SidePanelScroll`](components/ui/SidePanel.tsx.md#interface-SidePanelScroll) | function | ×6 | ×12 | The vertical scroll area of a sidebar, without the native scrollbar. | `src/frontend/components/ui/SidePanel.tsx:207-286` |
| [`usePillPopover`](components/ui/PillPopover.tsx.md#interface-usePillPopover) | function | ×6 | ×6 | Open state of a `PillPopover`: a press outside its trigger and panel or Escape closes it, closing puts focus inside the… | `src/frontend/components/ui/PillPopover.tsx:50-72` |
| [`FileImage`](components/content/MissingFile.tsx.md#interface-FileImage) | function | ×5 | ×5 | An `&lt;img>` that shows `MissingFile` once its source fails to load. | `src/frontend/components/content/MissingFile.tsx:52-57` |
| [`LIBRARY_ICON_CLASS`](components/ui/Library.tsx.md#interface-LIBRARY_ICON_CLASS) | constant | ×5 | ×12 | Icon buttons on a card or a section's row. | `src/frontend/components/ui/Library.tsx:17` |
| [`LibraryNote`](components/ui/Library.tsx.md#interface-LibraryNote) | function | ×5 | ×20 | A quiet line in place of cards, e.g. "No matches". | `src/frontend/components/ui/Library.tsx:41-43` |
| [`LibraryPageHead`](components/ui/Library.tsx.md#interface-LibraryPageHead) | function | ×5 | ×5 | The top row of a card's page: where the page belongs and its actions. | `src/frontend/components/ui/Library.tsx:118-125` |
| [`PickerGroup`](components/ui/CommandPicker.tsx.md#interface-PickerGroup) | interface | ×5 | ×7 | Headed section of a picker list, `label` omitted for a list without headings. | `src/frontend/components/ui/CommandPicker.tsx:32` |
| [`PillPopover`](components/ui/PillPopover.tsx.md#interface-PillPopover) | function | ×5 | ×10 | Pill trigger toggling an animated panel above or below it, `children` fill the panel. | `src/frontend/components/ui/PillPopover.tsx:102-183` |
| [`QUIET_BUTTON_CLASS`](components/ui/controlClasses.ts.md#interface-QUIET_BUTTON_CLASS) | constant | ×5 | ×9 |  | `src/frontend/components/ui/controlClasses.ts:7` |
| [`Switch`](components/ui/Switch.tsx.md#interface-Switch) | function | ×5 | ×5 | An on/off switch. Off: a recessed track (paper under surface-elevated). On: a filled ink track with a paper knob,… | `src/frontend/components/ui/Switch.tsx:9-25` |
| [`TopBarSlotProvider`](components/ui/top-bar/TopBarSlots.tsx.md#interface-TopBarSlotProvider) | function | ×5 | ×10 | A scope of top-bar slots: consumers below see only the slots registered inside it, so a nested provider hides the outer… | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:24-32` |
| [`closeView`](components/ui/snap-view/openViews.ts.md#interface-closeView) | function | ×5 | ×5 | Close the view's window or panel; what it shows stays. | `src/frontend/components/ui/snap-view/openViews.ts:183-187` |
| [`useIsContentShown`](components/ui/snap-view/content.ts.md#interface-useIsContentShown) | function | ×5 | ×5 | Whether the view `id` can be seen: false beside a tab that is not in front or behind another tab of the side panel,… | `src/frontend/components/ui/snap-view/content.ts:49-58` |
| [`useIsToolShown`](components/ui/snap-view/sidebarTools.ts.md#interface-useIsToolShown) | function | ×5 | ×5 | Whether the tool's view `id` can be seen: false in a collapsed sidebar or a tab that is not in front, where it need not… | `src/frontend/components/ui/snap-view/sidebarTools.ts:33-38` |
| [`CommentTray`](components/content/passages/CommentTray.tsx.md#interface-CommentTray) | function | ×4 | ×4 |  | `src/frontend/components/content/passages/CommentTray.tsx:15-53` |
| [`Field`](components/ui/Field.tsx.md#interface-Field) | function | ×4 | ×14 | Labelled form control: a small caption above `children`. | `src/frontend/components/ui/Field.tsx:11-19` |
| [`FileTree`](components/ui/file-tree/FileTree.tsx.md#interface-FileTree) | function | ×4 | ×6 | Render every hierarchy level with the same indentation, disclosure, selection and action rules. | `src/frontend/components/ui/file-tree/FileTree.tsx:199-466` |
| [`FloatingPicker`](components/ui/CommandPicker.tsx.md#interface-FloatingPicker) | function | ×4 | ×4 | Picker opened without a trigger (a shortcut): the list docks under the top bar's left end, `onClose` ends it. See… | `src/frontend/components/ui/CommandPicker.tsx:537-546` |
| [`HtmlFrame`](components/content/HtmlFrame.tsx.md#interface-HtmlFrame) | function | ×4 | ×4 |  | `src/frontend/components/content/HtmlFrame.tsx:95-136` |
| [`ICON_BUTTON_CLASS`](components/ui/controlClasses.ts.md#interface-ICON_BUTTON_CLASS) | constant | ×4 | ×5 |  | `src/frontend/components/ui/controlClasses.ts:9` |
| [`LazyPdfViewer`](components/content/LazyPdfViewer.tsx.md#interface-LazyPdfViewer) | constant | ×4 | ×4 | The single lazy entry point into PdfViewer and PdfPages. It lives in its own module on purpose: a dynamic import is… | `src/frontend/components/content/LazyPdfViewer.tsx:10-13` |
| [`LibraryScroll`](components/ui/Library.tsx.md#interface-LibraryScroll) | function | ×4 | ×10 | The scrolling part below the search or a page's head. | `src/frontend/components/ui/Library.tsx:36-38` |
| [`LibrarySearch`](components/ui/Library.tsx.md#interface-LibrarySearch) | function | ×4 | ×4 | The search line with the library's `actions` at its right. | `src/frontend/components/ui/Library.tsx:25-33` |
| [`LibrarySection`](components/ui/Library.tsx.md#interface-LibrarySection) | function | ×4 | ×10 | Cards under a name that folds them away. | `src/frontend/components/ui/Library.tsx:46-62` |
| [`PdfDocument`](components/content/pdf/pdfLayout.ts.md#interface-PdfDocument) | type | ×4 | ×7 |  | `src/frontend/components/content/pdf/pdfLayout.ts:3` |
| [`PopoverSelector`](components/ui/PopoverSelector.tsx.md#interface-PopoverSelector) | function | ×4 | ×4 |  | `src/frontend/components/ui/PopoverSelector.tsx:75-168` |
| [`ROW_SWITCH_CLASSES`](components/ui/ViewSwitch.tsx.md#interface-ROW_SWITCH_CLASSES) | constant | ×4 | ×4 | The look of a switch in the row of a sidebar: text alone, the chosen option brighter. | `src/frontend/components/ui/ViewSwitch.tsx:4-8` |
| [`SEPARATOR`](components/ui/ToolbarButtons.tsx.md#interface-SEPARATOR) | constant | ×4 | ×9 |  | `src/frontend/components/ui/ToolbarButtons.tsx:8` |
| [`SidePanel`](components/ui/SidePanel.tsx.md#interface-SidePanel) | function | ×4 | ×8 | A sidebar card floating at the `side` edge of the window, the app's one sidebar shape. | `src/frontend/components/ui/SidePanel.tsx:135-187` |
| [`TopBarPill`](components/ui/top-bar/TopBar.tsx.md#interface-TopBarPill) | function | ×4 | ×41 | Group controls on a raised surface: the composer's fill and depth, no outline. Hidden when empty. `ref` serves as a… | `src/frontend/components/ui/top-bar/TopBar.tsx:194-198` |
| [`TopBarSlot`](components/ui/top-bar/TopBarSlots.tsx.md#interface-TopBarSlot) | function | ×4 | ×44 | Registers the element `children` puts `ref` on as the `name` slot of the nearest provider. | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:35-39` |
| [`VisualOutputs`](components/content/VisualActions.tsx.md#interface-VisualOutputs) | function | ×4 | ×8 | Marks `children` as the output of a chat or thread, whose visuals can be saved. | `src/frontend/components/content/VisualActions.tsx:31-33` |
| [`commentsFor`](components/content/passages/commentStore.ts.md#interface-commentsFor) | function | ×4 | ×6 |  | `src/frontend/components/content/passages/commentStore.ts:32-39` |
| [`openSnapView`](components/ui/snap-view/defineSnapView.ts.md#interface-openSnapView) | function | ×4 | ×4 | Show the view as a window on top, wherever it was open before; `rect` places it. Returns its id. | `src/frontend/components/ui/snap-view/defineSnapView.ts:60-62` |
| [`openViews`](components/ui/snap-view/openViews.ts.md#interface-openViews) | constant | ×4 | ×6 |  | `src/frontend/components/ui/snap-view/openViews.ts:50` |
| [`useReportPreview`](components/ui/CommandPicker.tsx.md#interface-useReportPreview) | function | ×4 | ×4 | Tell the picker around a preview that loads by itself that the preview shows its content. | `src/frontend/components/ui/CommandPicker.tsx:106-109` |
| [`useShownContent`](components/ui/snap-view/content.ts.md#interface-useShownContent) | function | ×4 | ×4 | The `path` of `kind` last opened beside the tab in front or in a window, null without one. | `src/frontend/components/ui/snap-view/content.ts:21-24` |
| [`useTopBarFit`](components/ui/top-bar/TopBarFit.tsx.md#interface-useTopBarFit) | function | ×4 | ×4 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:24-26` |
| [`COMPOSER_ICON_BUTTON`](components/ui/ComposerMicButton.tsx.md#interface-COMPOSER_ICON_BUTTON) | constant | ×3 | ×3 | Round icon button of the composer's action row, e.g. its "+" and tools menus. | `src/frontend/components/ui/ComposerMicButton.tsx:10` |
| [`EditorPage`](components/ui/EditorPage.tsx.md#interface-EditorPage) | function | ×3 | ×6 |  | `src/frontend/components/ui/EditorPage.tsx:15-37` |
| [`EditorProperty`](components/ui/EditorPage.tsx.md#interface-EditorProperty) | function | ×3 | ×26 | One property on a line: its name and the control that changes it. | `src/frontend/components/ui/EditorPage.tsx:40-47` |
| [`ElevatedContainer`](components/ui/ElevatedContainer.tsx.md#interface-ElevatedContainer) | function | ×3 | ×8 | A surface whose background climbs one `ELEVATION_LADDER` rung per nesting level. | `src/frontend/components/ui/ElevatedContainer.tsx:24-45` |
| [`ElevationProvider`](components/ui/ElevatedContainer.tsx.md#interface-ElevationProvider) | function | ×3 | ×6 | Reset the nesting level for the outermost `ElevatedContainer`s below: to zero (--paper), or to `base`. | `src/frontend/components/ui/ElevatedContainer.tsx:13-15` |
| [`FIELD_CLASS`](components/ui/controlClasses.ts.md#interface-FIELD_CLASS) | constant | ×3 | ×7 |  | `src/frontend/components/ui/controlClasses.ts:3` |
| [`InlineText`](components/ui/InlineText.tsx.md#interface-InlineText) | function | ×3 | ×6 | Text edited in place: a click or Enter opens the editor, Enter or leaving saves, Esc cancels. | `src/frontend/components/ui/InlineText.tsx:33-143` |
| [`LibraryCard`](components/ui/Library.tsx.md#interface-LibraryCard) | function | ×3 | ×4 | An entry that opens something as a whole: title, summary and a quiet last line. In a list it has no box, on its own it… | `src/frontend/components/ui/Library.tsx:75-115` |
| [`ListRow`](components/ui/ListRow.tsx.md#interface-ListRow) | function | ×3 | ×4 |  | `src/frontend/components/ui/ListRow.tsx:51-77` |
| [`MissingFile`](components/content/MissingFile.tsx.md#interface-MissingFile) | function | ×3 | ×3 | Says that the file `name` is missing, in place of its content. | `src/frontend/components/content/MissingFile.tsx:16-27` |
| [`OpenView`](components/ui/snap-view/openViews.ts.md#interface-OpenView) | interface | ×3 | ×5 |  | `src/frontend/components/ui/snap-view/openViews.ts:20-34` |
| [`PanelToggleButton`](components/ui/PanelToggleButton.tsx.md#interface-PanelToggleButton) | function | ×3 | ×6 | Icon button toggling the panel on `side`: its close icon while `open`, its open icon otherwise. | `src/frontend/components/ui/PanelToggleButton.tsx:9-26` |
| [`SessionCard`](components/ui/SessionCard.tsx.md#interface-SessionCard) | function | ×3 | ×3 |  | `src/frontend/components/ui/SessionCard.tsx:22-38` |
| [`Skeleton`](components/ui/Skeleton.tsx.md#interface-Skeleton) | function | ×3 | ×3 |  | `src/frontend/components/ui/Skeleton.tsx:7-16` |
| [`SnapViewKind`](components/ui/snap-view/defineSnapView.ts.md#interface-SnapViewKind) | interface | ×3 | ×3 |  | `src/frontend/components/ui/snap-view/defineSnapView.ts:8-26` |
| [`WholeOutput`](components/content/WholeOutput.tsx.md#interface-WholeOutput) | function | ×3 | ×6 |  | `src/frontend/components/content/WholeOutput.tsx:12-20` |
| [`commentsMessage`](components/content/passages/passage.ts.md#interface-commentsMessage) | function | ×3 | ×3 | `comments` as one message to an agent. | `src/frontend/components/content/passages/passage.ts:162-169` |
| [`loadMarkdownRenderer`](components/content/markdown/loadRenderer.ts.md#interface-loadMarkdownRenderer) | function | ×3 | ×3 | Load the renderer unless it is there; a load that failed is tried again by the next call. | `src/frontend/components/content/markdown/loadRenderer.ts:52-55` |
| [`snapViewKind`](components/ui/snap-view/defineSnapView.ts.md#interface-snapViewKind) | function | ×3 | ×4 | The definition of an open view, undefined for one stored by a version that had another kind. | `src/frontend/components/ui/snap-view/defineSnapView.ts:50-52` |
| [`useDetachDrag`](components/ui/snap-view/detachDrag.ts.md#interface-useDetachDrag) | function | ×3 | ×4 | The press handler of a handle that takes a view out of its place; `onDetach` opens its window at the given place once… | `src/frontend/components/ui/snap-view/detachDrag.ts:79-124` |
| [`useDiagramDetail`](components/diagram/useDiagramDetail.ts.md#interface-useDiagramDetail) | constant | ×3 | ×3 | The detail level of the surrounding `DiagramSurface`, `full` outside of one. | `src/frontend/components/diagram/useDiagramDetail.ts:24` |
| [`useFileTree`](components/ui/file-tree/useFileTree.ts.md#interface-useFileTree) | function | ×3 | ×3 | Share persisted expansion across mounted tabs without activating their contents. | `src/frontend/components/ui/file-tree/useFileTree.ts:25-49` |
| [`useLoadFailure`](components/content/MissingFile.tsx.md#interface-useLoadFailure) | function | ×3 | ×3 | Whether loading `source` failed, as reported through `onError`. | `src/frontend/components/content/MissingFile.tsx:35-41` |
| [`useProjectFilter`](components/ui/CommandPicker.tsx.md#interface-useProjectFilter) | function | ×3 | ×3 | Project filter of a picker: "All", then `projects` in the order given (most recently used first), then `extras` (views… | `src/frontend/components/ui/CommandPicker.tsx:491-514` |
| [`useSendComments`](components/content/passages/useSendComments.ts.md#interface-useSendComments) | function | ×3 | ×3 | `prepare` runs first, e.g. to save the text the lines count in; `submit` answers whether the agent has the message. | `src/frontend/components/content/passages/useSendComments.ts:10-31` |
| [`useTopBarSlot`](components/ui/top-bar/TopBarSlots.tsx.md#interface-useTopBarSlot) | function | ×3 | ×9 | The element registered as the `name` slot, null while none is mounted. | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:42-44` |
| [`visualTitle`](components/content/visualFiles.ts.md#interface-visualTitle) | constant | ×3 | ×3 | `name` as the user gave it. | `src/frontend/components/content/visualFiles.ts:11` |
| [`ArchitectureIcon`](components/ui/ArchitectureIcon.tsx.md#interface-ArchitectureIcon) | function | ×2 | ×2 | Layered-plane glyph: a gridded top layer over two plain ones, drawn like lucide icons. | `src/frontend/components/ui/ArchitectureIcon.tsx:2-14` |
| [`AskCard`](components/content/passages/PassageCards.tsx.md#interface-AskCard) | function | ×2 | ×2 | Asks and shows the answer in place; another question may follow, the card stays until it is closed. | `src/frontend/components/content/passages/PassageCards.tsx:60-98` |
| [`AssistantChat`](components/content/AssistantChat.tsx.md#interface-AssistantChat) | function | ×2 | ×2 | Message list and composer of an assistant chat. `renderActions` adds controls under finished replies, not under failed… | `src/frontend/components/content/AssistantChat.tsx:147-205` |
| [`BARRIER_TOP`](components/ui/top-bar/TopBarFit.tsx.md#interface-BARRIER_TOP) | constant | ×2 | ×2 | The barrier mode of the top bar: a surface below it starts here, as `top-*`, `pt-*` and in px: the bar's bottom (3.5 +… | `src/frontend/components/ui/top-bar/TopBarFit.tsx:47` |
| [`BoardColumn`](components/ui/BoardColumn.tsx.md#interface-BoardColumn) | function | ×2 | ×4 | Kanban column: an elevated frame with a quiet title, its count (hidden and the title dimmed when empty) and an optional… | `src/frontend/components/ui/BoardColumn.tsx:28-48` |
| [`ComposerEditorHandle`](components/ui/ComposerEditor.tsx.md#interface-ComposerEditorHandle) | interface | ×2 | ×2 | What owners of the editor reach through its ref. | `src/frontend/components/ui/ComposerEditor.tsx:34-39` |
| [`ComposerMicButton`](components/ui/ComposerMicButton.tsx.md#interface-ComposerMicButton) | function | ×2 | ×2 | Dictation toggle that writes into `value`. | `src/frontend/components/ui/ComposerMicButton.tsx:21-51` |
| [`ConfirmDialog`](components/ui/Dialog.tsx.md#interface-ConfirmDialog) | function | ×2 | ×2 | A yes/no question in a dialog window: Enter confirms (unless on Cancel), Escape and the backdrop cancel. | `src/frontend/components/ui/Dialog.tsx:15-46` |
| [`ConnectionStatus`](components/ui/ConnectionStatus.tsx.md#interface-ConnectionStatus) | function | ×2 | ×2 | The connection state as a small status line: dot and word, nothing while the backend is reachable. | `src/frontend/components/ui/ConnectionStatus.tsx:16-25` |
| [`DataTable`](components/ui/DataTable.tsx.md#interface-DataTable) | function | ×2 | ×2 |  | `src/frontend/components/ui/DataTable.tsx:52-111` |
| [`DiagramCard`](components/diagram/DiagramCard.tsx.md#interface-DiagramCard) | function | ×2 | ×4 |  | `src/frontend/components/diagram/DiagramCard.tsx:25-42` |
| [`DiagramLine`](components/diagram/DiagramLine.tsx.md#interface-DiagramLine) | function | ×2 | ×3 |  | `src/frontend/components/diagram/DiagramLine.tsx:65-102` |
| [`DiagramSurface`](components/diagram/DiagramSurface.tsx.md#interface-DiagramSurface) | function | ×2 | ×3 | A diagram on a canvas to pan and zoom; fills its parent's box. | `src/frontend/components/diagram/DiagramSurface.tsx:69-131` |
| [`DiagramSurfaceHandle`](components/diagram/DiagramSurface.tsx.md#interface-DiagramSurfaceHandle) | interface | ×2 | ×2 |  | `src/frontend/components/diagram/DiagramSurface.tsx:25-37` |
| [`EditorSection`](components/ui/EditorPage.tsx.md#interface-EditorSection) | function | ×2 | ×4 | A part of the content under a quiet name. | `src/frontend/components/ui/EditorPage.tsx:50-57` |
| [`FileVideo`](components/content/MissingFile.tsx.md#interface-FileVideo) | function | ×2 | ×2 | A `&lt;video>` that shows `MissingFile` once its source fails to load. | `src/frontend/components/content/MissingFile.tsx:60-64` |
| [`LIBRARY_CARD_CLASS`](components/ui/Library.tsx.md#interface-LIBRARY_CARD_CLASS) | constant | ×2 | ×2 | The surface of a card, for one that is no `LibraryCard`, e.g. a text edited in place. | `src/frontend/components/ui/Library.tsx:15` |
| [`LibraryCards`](components/ui/Library.tsx.md#interface-LibraryCards) | function | ×2 | ×6 | The cards of a section, each in an `&lt;li>`: one below the other in the sidebar, in columns in a wide window. Only space… | `src/frontend/components/ui/Library.tsx:65-67` |
| [`Meter`](components/ui/Meter.tsx.md#interface-Meter) | function | ×2 | ×2 | Hairline bar filled to `percent`, in muted ink. | `src/frontend/components/ui/Meter.tsx:2-6` |
| [`PDF_SCOPES`](components/content/pdf/pdfPassages.ts.md#interface-PDF_SCOPES) | constant | ×2 | ×2 |  | `src/frontend/components/content/pdf/pdfPassages.ts:22-31` |
| [`PdfPageBox`](components/content/PdfViewer.tsx.md#interface-PdfPageBox) | type | ×2 | ×2 | Page layout set by the parent: page `width`, and the scroller's px above the first page and below the last. | `src/frontend/components/content/PdfViewer.tsx:37` |
| [`PdfReveal`](components/content/PdfViewer.tsx.md#interface-PdfReveal) | type | ×2 | ×2 | A spot to bring into view: `y` PDF points down from the top of 1-based `page`, or the middle of the first text line of… | `src/frontend/components/content/PdfViewer.tsx:40` |
| [`PdfWord`](components/content/pdf/pdfText.ts.md#interface-PdfWord) | type | ×2 | ×2 | The word at a double-clicked spot: its `text` (empty when none), the 0-based `offset` of the clicked character in it… | `src/frontend/components/content/pdf/pdfText.ts:13` |
| [`Placement`](components/ui/TreeGuides.tsx.md#interface-Placement) | interface | ×2 | ×7 | Where a row sits in the tree: its depth, whether it is its parent's last child, and which guides of the levels above… | `src/frontend/components/ui/TreeGuides.tsx:30` |
| [`PlotDraft`](components/content/PlotDraft.tsx.md#interface-PlotDraft) | function | ×2 | ×2 |  | `src/frontend/components/content/PlotDraft.tsx:7-13` |
| [`RENDER_WIDTH`](components/content/pdf/pdfLayout.ts.md#interface-RENDER_WIDTH) | constant | ×2 | ×2 | Max render width in px, and vertical gap between pages in px. | `src/frontend/components/content/pdf/pdfLayout.ts:7` |
| [`ROOT_PLACEMENT`](components/ui/TreeGuides.tsx.md#interface-ROOT_PLACEMENT) | constant | ×2 | ×3 |  | `src/frontend/components/ui/TreeGuides.tsx:32` |
| [`ReadPassage`](components/content/passages/Passages.tsx.md#interface-ReadPassage) | interface | ×2 | ×2 | What a surface knows about a selected range. | `src/frontend/components/content/passages/Passages.tsx:23-29` |
| [`ResizeEdges`](components/ui/columnResize.tsx.md#interface-ResizeEdges) | function | ×2 | ×2 | Drag strips on a card's side edges, lit on hover like the sidebars' (`SidePanel`); the card's wrapper must be… | `src/frontend/components/ui/columnResize.tsx:72-82` |
| [`ResizeStart`](components/ui/columnResize.tsx.md#interface-ResizeStart) | type | ×2 | ×2 |  | `src/frontend/components/ui/columnResize.tsx:13` |
| [`RowAction`](components/ui/ListRow.tsx.md#interface-RowAction) | interface | ×2 | ×2 |  | `src/frontend/components/ui/ListRow.tsx:15-21` |
| [`SESSION_TEXT_WIDTH`](components/ui/SessionCard.tsx.md#interface-SESSION_TEXT_WIDTH) | constant | ×2 | ×2 | Widest its lines get, one value so their edges line up. | `src/frontend/components/ui/SessionCard.tsx:7` |
| [`SelectedPassage`](components/content/passages/Passages.tsx.md#interface-SelectedPassage) | interface | ×2 | ×3 |  | `src/frontend/components/content/passages/Passages.tsx:31` |
| [`SnapRect`](components/ui/snap-view/openViews.ts.md#interface-SnapRect) | interface | ×2 | ×3 |  | `src/frontend/components/ui/snap-view/openViews.ts:10` |
| [`SnapSlot`](components/ui/snap-view/SnapContent.tsx.md#interface-SnapSlot) | function | ×2 | ×2 | Where the content of view `id` shows. Of several, the one `isFront` or else the one mounted last holds it; when that… | `src/frontend/components/ui/snap-view/SnapContent.tsx:53-70` |
| [`Spinner`](components/ui/PageChrome.tsx.md#interface-Spinner) | function | ×2 | ×4 | Centered loading indicator of a window's content. | `src/frontend/components/ui/PageChrome.tsx:7-13` |
| [`TREE_LABEL_TEXT`](components/ui/TreeGuides.tsx.md#interface-TREE_LABEL_TEXT) | constant | ×2 | ×4 | A row's label text; the caller adds its ink. | `src/frontend/components/ui/TreeGuides.tsx:25` |
| [`TREE_LINE_HEIGHT_PX`](components/ui/TreeGuides.tsx.md#interface-TREE_LINE_HEIGHT_PX) | constant | ×2 | ×5 | One line of a row. | `src/frontend/components/ui/TreeGuides.tsx:16` |
| [`TREE_ROW`](components/ui/TreeGuides.tsx.md#interface-TREE_ROW) | constant | ×2 | ×2 | A row's frame: `relative` for its guides, a hover tint and a keyboard focus ring. | `src/frontend/components/ui/TreeGuides.tsx:23` |
| [`ToolButton`](components/ui/ToolbarButtons.tsx.md#interface-ToolButton) | function | ×2 | ×5 | Icon-only toolbar button. `active` styles it as the selected tool, `toggle` also reports that as aria-pressed. | `src/frontend/components/ui/ToolbarButtons.tsx:13-24` |
| [`TopBarExtra`](components/ui/top-bar/TopBarFit.tsx.md#interface-TopBarExtra) | function | ×2 | ×6 | Part of a control that collapses when the bar is short of room (`collapsed`). `TopBar` reads its natural and its… | `src/frontend/components/ui/top-bar/TopBarFit.tsx:32-40` |
| [`TreeChevron`](components/ui/TreeGuides.tsx.md#interface-TreeChevron) | function | ×2 | ×3 | A chevron that turns while its row is open. | `src/frontend/components/ui/TreeGuides.tsx:53-55` |
| [`TreeLead`](components/ui/TreeGuides.tsx.md#interface-TreeLead) | function | ×2 | ×3 | A row's tree marks, placed over the whole row: the guides of the levels above, the elbow into its mark slot, the guide… | `src/frontend/components/ui/TreeGuides.tsx:79-107` |
| [`TreeMark`](components/ui/TreeGuides.tsx.md#interface-TreeMark) | function | ×2 | ×6 | A row's mark (a status glyph, a chevron), centred in the slot at `depth`; with `label` it is an image of that name. | `src/frontend/components/ui/TreeGuides.tsx:58-72` |
| [`TreeMeta`](components/ui/TreeGuides.tsx.md#interface-TreeMeta) | function | ×2 | ×4 | A row's meta values, or the columns' headers when `texts` is omitted, right-aligned in their columns. `cell` names the… | `src/frontend/components/ui/TreeGuides.tsx:121-134` |
| [`TreeMetaColumn`](components/ui/TreeGuides.tsx.md#interface-TreeMetaColumn) | interface | ×2 | ×2 | A right-aligned meta column: its key, its header and its width in characters of the meta text. | `src/frontend/components/ui/TreeGuides.tsx:110` |
| [`UndoRedoButtons`](components/ui/ToolbarButtons.tsx.md#interface-UndoRedoButtons) | function | ×2 | ×2 | Undo and Redo, with `separator` between them. | `src/frontend/components/ui/ToolbarButtons.tsx:27-40` |
| [`childPlacement`](components/ui/TreeGuides.tsx.md#interface-childPlacement) | function | ×2 | ×7 |  | `src/frontend/components/ui/TreeGuides.tsx:34-37` |
| [`floatViewsOfTab`](components/ui/snap-view/openViews.ts.md#interface-floatViewsOfTab) | function | ×2 | ×2 | Show the views docked in tab `tabId` as windows, for one that goes without the user closing it; its own view goes with… | `src/frontend/components/ui/snap-view/openViews.ts:201-204` |
| [`frameFontSize`](components/content/MissingFile.tsx.md#interface-frameFontSize) | function | ×2 | ×2 | `fontSize` for a frame `width` canvas units wide: it scales with the frame, so it reads at any zoom that shows the… | `src/frontend/components/content/MissingFile.tsx:30-32` |
| [`frontTab`](components/ui/snap-view/content.ts.md#interface-frontTab) | constant | ×2 | ×2 | Id of the tab in front, null before there is one. | `src/frontend/components/ui/snap-view/content.ts:13` |
| [`isDiagramPath`](components/content/visualFiles.ts.md#interface-isDiagramPath) | constant | ×2 | ×2 |  | `src/frontend/components/content/visualFiles.ts:8` |
| [`isPlotPath`](components/content/visualFiles.ts.md#interface-isPlotPath) | constant | ×2 | ×4 |  | `src/frontend/components/content/visualFiles.ts:7` |
| [`isRemoveRowKey`](components/ui/CommandPicker.tsx.md#interface-isRemoveRowKey) | function | ×2 | ×2 | A bare Delete with the search caret at its end (before that it edits the search): the key that removes the highlighted… | `src/frontend/components/ui/CommandPicker.tsx:185-189` |
| [`neighbourKey`](components/ui/CommandPicker.tsx.md#interface-neighbourKey) | function | ×2 | ×2 | The row after `key` in `list`, the one before it at the end: where the highlight goes once `key`'s row is removed. | `src/frontend/components/ui/CommandPicker.tsx:192-195` |
| [`nestCards`](components/diagram/nestedNodes.ts.md#interface-nestCards) | function | ×2 | ×2 | React Flow nodes for the cards, parents before their children; `contentOf` gives what placement does not decide, such… | `src/frontend/components/diagram/nestedNodes.ts:33-50` |
| [`openSidebarTool`](components/ui/snap-view/sidebarTools.ts.md#interface-openSidebarTool) | function | ×2 | ×2 | Show the tool at `path`: where it is open already, else in the sidebar, which it opens. | `src/frontend/components/ui/snap-view/sidebarTools.ts:79-87` |
| [`ownedViewId`](components/ui/snap-view/openViews.ts.md#interface-ownedViewId) | function | ×2 | ×2 | Id of the view of `kind` tab `owner` renders itself, open or not. | `src/frontend/components/ui/snap-view/openViews.ts:93-95` |
| [`passageText`](components/content/passages/passageText.ts.md#interface-passageText) | function | ×2 | ×2 | The text of `range`, the current selection, when it lies in `container`; a triple click's range may end at the start of… | `src/frontend/components/content/passages/passageText.ts:21-30` |
| [`readPdfPassage`](components/content/pdf/pdfPassages.ts.md#interface-readPdfPassage) | function | ×2 | ×2 | The selected text when it lies on one page. | `src/frontend/components/content/pdf/pdfPassages.ts:34-39` |
| [`returnView`](components/ui/snap-view/openViews.ts.md#interface-returnView) | function | ×2 | ×3 | Give the view back to the tab that owns it, which shows it in full again. | `src/frontend/components/ui/snap-view/openViews.ts:190-192` |
| [`roundedPageClip`](components/ui/top-bar/TopBarFit.tsx.md#interface-roundedPageClip) | function | ×2 | ×2 | `clip-path` of a box that pages or cards scroll through beneath the floating top bar: cut to a centered `width` (CSS… | `src/frontend/components/ui/top-bar/TopBarFit.tsx:61-64` |
| [`sidebarTakeover`](components/ui/SidebarTakeover.tsx.md#interface-sidebarTakeover) | constant | ×2 | ×3 |  | `src/frontend/components/ui/SidebarTakeover.tsx:24` |
| [`surfaceClass`](components/ui/PillPopover.tsx.md#interface-surfaceClass) | constant | ×2 | ×2 | Raised card look shared by the panel and anything shown beside it. | `src/frontend/components/ui/PillPopover.tsx:20` |
| [`textStartPx`](components/ui/TreeGuides.tsx.md#interface-textStartPx) | constant | ×2 | ×8 | Where a row's text starts after `slots` mark-wide slots (its mark, a chevron). | `src/frontend/components/ui/TreeGuides.tsx:40` |
| [`useAltKeyPicker`](components/ui/CommandPicker.tsx.md#interface-useAltKeyPicker) | function | ×2 | ×2 | Open state of a `FloatingPicker`: Alt+`key` (only modifier, not from a terminal) toggles it in the active tab while… | `src/frontend/components/ui/CommandPicker.tsx:520-534` |
| [`useAssistantChat`](components/content/AssistantChat.tsx.md#interface-useAssistantChat) | function | ×2 | ×2 | Stateless-backend chat: the whole history and `systemPrompt` go with every turn. | `src/frontend/components/content/AssistantChat.tsx:75-102` |
| [`useColumnWidth`](components/ui/columnResize.tsx.md#interface-useColumnWidth) | function | ×2 | ×2 | The chat column width, shared by every chat and Pi session: the `[data-chat-column]` box, never narrower than its… | `src/frontend/components/ui/columnResize.tsx:67-69` |
| [`useComments`](components/content/passages/commentStore.ts.md#interface-useComments) | function | ×2 | ×2 |  | `src/frontend/components/content/passages/commentStore.ts:128-130` |
| [`useHasTopBarSlot`](components/ui/top-bar/TopBarSlots.tsx.md#interface-useHasTopBarSlot) | function | ×2 | ×2 | Whether every one of `names` has a mounted slot, for layouts that differ when their controls live in the top bar. | `src/frontend/components/ui/top-bar/TopBarSlots.tsx:47-50` |
| [`useInlineRename`](components/ui/file-tree/useInlineRename.ts.md#interface-useInlineRename) | function | ×2 | ×2 | Which row of a tree is being renamed: one at a time, by a `key` unique across the trees showing it. | `src/frontend/components/ui/file-tree/useInlineRename.ts:20-30` |
| [`useOneShotStream`](components/content/AssistantChat.tsx.md#interface-useOneShotStream) | function | ×2 | ×2 | One streamed reply to a single question. A failed stream's message is the last line of `text` with `appendErrors`,… | `src/frontend/components/content/AssistantChat.tsx:105-123` |
| [`usePathTree`](components/ui/file-tree/useFileTree.ts.md#interface-usePathTree) | function | ×2 | ×2 | Expansion for path-keyed trees: everything starts collapsed, and collapsing a folder collapses its contents. With… | `src/frontend/components/ui/file-tree/useFileTree.ts:64-84` |
| [`BARRIER_PAD`](components/ui/top-bar/TopBarFit.tsx.md#interface-BARRIER_PAD) | constant | ×1 | ×2 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:48` |
| [`BARRIER_TOP_PX`](components/ui/top-bar/TopBarFit.tsx.md#interface-BARRIER_TOP_PX) | constant | ×1 | ×2 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:49` |
| [`BarButton`](components/ui/snap-view/SnapBar.tsx.md#interface-BarButton) | function | ×1 | ×1 | A button of the bar, drawn like the delete button of an image on the canvas. | `src/frontend/components/ui/snap-view/SnapBar.tsx:11-17` |
| [`COMPOSER_CARD_CLASS`](components/ui/Composer.tsx.md#interface-COMPOSER_CARD_CLASS) | constant | ×1 | ×1 | The composer's card around its draft and action row. It floats over the turns on a color level of its own… | `src/frontend/components/ui/Composer.tsx:19` |
| [`COMPOSER_ICON_BUTTON`](components/ui/ComposerMicButton.tsx.md#interface-COMPOSER_ICON_BUTTON) | re-export | ×1 | ×1 | from src/frontend/components/ui/ComposerMicButton.tsx | `src/frontend/components/ui/Composer.tsx:11` |
| [`CardMeta`](components/ui/ContainerCard.tsx.md#interface-CardMeta) | function | ×1 | ×1 | A container's meta line: its stage and spend on a quiet line under the title and the description toggle. | `src/frontend/components/ui/ContainerCard.tsx:9-25` |
| [`Composer`](components/ui/Composer.tsx.md#interface-Composer) | function | ×1 | ×2 | Message card: growing draft editor over an action row with dictation and send/stop. | `src/frontend/components/ui/Composer.tsx:39-84` |
| [`ComposerEditor`](components/ui/ComposerEditor.tsx.md#interface-ComposerEditor) | constant | ×1 | ×1 | A growing markdown editor for a composer's draft, scrolling past `MAX_HEIGHT_PX`. | `src/frontend/components/ui/ComposerEditor.tsx:59-161` |
| [`ComposerSendButton`](components/ui/Composer.tsx.md#interface-ComposerSendButton) | function | ×1 | ×1 | Stop while streaming, a spinner while `busy`, send otherwise; `ready` already includes "not disabled". `hasFollowUp`… | `src/frontend/components/ui/Composer.tsx:87-107` |
| [`Container`](components/ui/ContainerCard.tsx.md#interface-Container) | function | ×1 | ×4 | A card-shaped container in a column. Top to bottom: the title row (a button that opens and closes the container: title… | `src/frontend/components/ui/ContainerCard.tsx:31-75` |
| [`DEFAULT_DRAG_KIND`](components/ui/file-tree/FileTree.tsx.md#interface-DEFAULT_DRAG_KIND) | constant | ×1 | ×1 |  | `src/frontend/components/ui/file-tree/FileTree.tsx:121` |
| [`DataTableColumn`](components/ui/DataTable.tsx.md#interface-DataTableColumn) | interface | ×1 | ×2 |  | `src/frontend/components/ui/DataTable.tsx:12-18` |
| [`DiagramConnection`](components/diagram/useConnectionRoutes.ts.md#interface-DiagramConnection) | interface | ×1 | ×3 |  | `src/frontend/components/diagram/useConnectionRoutes.ts:24-30` |
| [`DiagramDetail`](components/diagram/useDiagramDetail.ts.md#interface-DiagramDetail) | type | ×1 | ×1 | - `full`: text at its normal size is readable | `src/frontend/components/diagram/useDiagramDetail.ts:10` |
| [`DiagramDetails`](components/diagram/DiagramDetails.tsx.md#interface-DiagramDetails) | function | ×1 | ×2 | Lays a diagram out with the details of what is selected; fills its parent's box. | `src/frontend/components/diagram/DiagramDetails.tsx:93-136` |
| [`EDITOR_INPUT_CLASS`](components/ui/EditorPage.tsx.md#interface-EDITOR_INPUT_CLASS) | constant | ×1 | ×4 | A text field of the page, without a box. | `src/frontend/components/ui/EditorPage.tsx:12` |
| [`EDITOR_TITLE_CLASS`](components/ui/EditorPage.tsx.md#interface-EDITOR_TITLE_CLASS) | constant | ×1 | ×1 |  | `src/frontend/components/ui/EditorPage.tsx:13` |
| [`FALLBACK_SIZE`](components/diagram/nestedNodes.ts.md#interface-FALLBACK_SIZE) | constant | ×1 | ×1 | The size of a card React Flow has not measured yet, and of a card's first render. | `src/frontend/components/diagram/nestedNodes.ts:9` |
| [`FRAME_RADIUS_PX`](components/ui/snap-view/frame.ts.md#interface-FRAME_RADIUS_PX) | constant | ×1 | ×1 | Corner radius in px. | `src/frontend/components/ui/snap-view/frame.ts:5` |
| [`FRAME_RESIZE_TICKS`](components/ui/snap-view/frame.ts.md#interface-FRAME_RESIZE_TICKS) | constant | ×1 | ×1 | Corner ticks, in a 16 px box at the bottom right. | `src/frontend/components/ui/snap-view/frame.ts:3` |
| [`FileTreeCreateChoice`](components/ui/file-tree/FileTree.tsx.md#interface-FileTreeCreateChoice) | interface | ×1 | ×1 | A second input of a create form, e.g. the branch a new worktree starts from. | `src/frontend/components/ui/file-tree/FileTree.tsx:21-29` |
| [`FindBar`](components/ui/FindBar.tsx.md#interface-FindBar) | function | ×1 | ×1 | Mount once per page. Enter and Shift+Enter step through the hits, Escape closes. | `src/frontend/components/ui/FindBar.tsx:63-429` |
| [`InSnapBar`](components/ui/snap-view/SnapContent.tsx.md#interface-InSnapBar) | function | ×1 | ×2 | Renders `children` into the bar of the frame view `id` lies in, nothing while it has none. | `src/frontend/components/ui/snap-view/SnapContent.tsx:146-149` |
| [`LazyPdfPages`](components/content/LazyPdfViewer.tsx.md#interface-LazyPdfPages) | constant | ×1 | ×1 |  | `src/frontend/components/content/LazyPdfViewer.tsx:15-18` |
| [`LineRange`](components/content/passages/passage.ts.md#interface-LineRange) | interface | ×1 | ×1 | 1-based and inclusive. | `src/frontend/components/content/passages/passage.ts:27` |
| [`MAX_ZOOM`](components/diagram/useSurfaceCamera.ts.md#interface-MAX_ZOOM) | constant | ×1 | ×1 |  | `src/frontend/components/diagram/useSurfaceCamera.ts:23` |
| [`MIN_ZOOM`](components/diagram/useSurfaceCamera.ts.md#interface-MIN_ZOOM) | constant | ×1 | ×1 | The zoom range at a host scale of 1; a surface's limits are these times its `hostScale`. | `src/frontend/components/diagram/useSurfaceCamera.ts:22` |
| [`NO_TOP_BAR_FIT`](components/ui/top-bar/TopBarFit.tsx.md#interface-NO_TOP_BAR_FIT) | constant | ×1 | ×1 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:19` |
| [`NestableCard`](components/diagram/nestedNodes.ts.md#interface-NestableCard) | interface | ×1 | ×2 |  | `src/frontend/components/diagram/nestedNodes.ts:11-19` |
| [`OpenItemProvider`](components/ui/snap-view/SnapContent.tsx.md#interface-OpenItemProvider) | constant | ×1 | ×2 | Gives the views that fill a tab what `SnapContentLayer` gives the others. | `src/frontend/components/ui/snap-view/SnapContent.tsx:155` |
| [`Outline`](components/content/markdown/Outline.tsx.md#interface-Outline) | function | ×1 | ×1 |  | `src/frontend/components/content/markdown/Outline.tsx:30-57` |
| [`OwnSnapContent`](components/ui/snap-view/SnapContent.tsx.md#interface-OwnSnapContent) | function | ×1 | ×2 | Content of the view `id` that the calling tab renders itself, so it keeps the tab's contexts and state wherever it… | `src/frontend/components/ui/snap-view/SnapContent.tsx:103-125` |
| [`PAGE_CLASS`](components/ui/top-bar/TopBarFit.tsx.md#interface-PAGE_CLASS) | constant | ×1 | ×1 | The look of a page (Neovim, the rendered file) on a barrier surface: rounded, raised, clipping what scrolls inside it. | `src/frontend/components/ui/top-bar/TopBarFit.tsx:53` |
| [`PAGE_GAP`](components/content/pdf/pdfLayout.ts.md#interface-PAGE_GAP) | constant | ×1 | ×1 |  | `src/frontend/components/content/pdf/pdfLayout.ts:8` |
| [`PAGE_GUTTER`](components/ui/top-bar/TopBarFit.tsx.md#interface-PAGE_GUTTER) | constant | ×1 | ×1 |  | `src/frontend/components/ui/top-bar/TopBarFit.tsx:50` |
| [`PAGE_SIDE_GAP`](components/content/pdf/pdfLayout.ts.md#interface-PAGE_SIDE_GAP) | constant | ×1 | ×1 | Gap left and right of a fitted page. The scroller reserves its scrollbar gutter on both edges, so the page stays… | `src/frontend/components/content/pdf/pdfLayout.ts:10` |
| [`PDF_OPTIONS`](components/content/pdf/pdfjsWorker.ts.md#interface-PDF_OPTIONS) | constant | ×1 | ×1 | `options` of every react-pdf `Document`: one object, since a changed identity reloads the document. | `src/frontend/components/content/pdf/pdfjsWorker.ts:8` |
| [`PICKER_PANEL_RADIUS_PX`](components/ui/CommandPicker.tsx.md#interface-PICKER_PANEL_RADIUS_PX) | constant | ×1 | ×1 | Corner radius of `PICKER_PANEL_CLASS` (rounded-2xl), a tab previewed in the window is clipped to it. | `src/frontend/components/ui/CommandPicker.tsx:29` |
| [`PUT_AWAY`](components/ui/snap-view/openViews.ts.md#interface-PUT_AWAY) | constant | ×1 | ×1 | `dockedIn` of a tab's own view that shows nowhere: closing it would lose what the tab holds in it, e.g. unsaved text. | `src/frontend/components/ui/snap-view/openViews.ts:39` |
| [`PassageActions`](components/content/passages/PassageActions.tsx.md#interface-PassageActions) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/PassageActions.tsx:20-34` |
| [`PassageComment`](components/content/passages/passage.ts.md#interface-PassageComment) | interface | ×1 | ×1 |  | `src/frontend/components/content/passages/passage.ts:29-44` |
| [`PdfViewer`](components/content/PdfViewer.tsx.md#interface-PdfViewer) | function | ×1 | ×2 | PDF viewer with zoom and page tracking. | `src/frontend/components/content/PdfViewer.tsx:76-464` |
| [`PreviewControls`](components/ui/CommandPicker.tsx.md#interface-PreviewControls) | function | ×1 | ×2 | The clickable part of a picker's preview, which lets the pointer through elsewhere: a press on it keeps the picker open… | `src/frontend/components/ui/CommandPicker.tsx:247-250` |
| [`SIDEBAR_CARD_CLASS`](components/ui/SidePanel.tsx.md#interface-SIDEBAR_CARD_CLASS) | constant | ×1 | ×1 | Look of a sidebar card, shared by every floating card that should read as a sidebar (the picker's finder too): the… | `src/frontend/components/ui/SidePanel.tsx:33` |
| [`SIDEBAR_DOCK`](components/ui/snap-view/openViews.ts.md#interface-SIDEBAR_DOCK) | constant | ×1 | ×1 | `dockedIn` of the view in the left sidebar. | `src/frontend/components/ui/snap-view/openViews.ts:37` |
| [`SaveAsModal`](components/ui/SaveAsModal.tsx.md#interface-SaveAsModal) | function | ×1 | ×1 | Modal with one text input; Enter submits the trimmed value. | `src/frontend/components/ui/SaveAsModal.tsx:23-55` |
| [`SendStopButton`](components/content/AssistantChat.tsx.md#interface-SendStopButton) | function | ×1 | ×1 | Stop button while streaming, otherwise the send button. | `src/frontend/components/content/AssistantChat.tsx:126-144` |
| [`SidebarHead`](components/ui/snap-view/SidebarView.tsx.md#interface-SidebarHead) | function | ×1 | ×1 | The sidebar's top row. A docked tool is taken out by its button or by dragging the row. | `src/frontend/components/ui/snap-view/SidebarView.tsx:23-44` |
| [`SidebarTakeoverContent`](components/ui/SidebarTakeover.tsx.md#interface-SidebarTakeoverContent) | function | ×1 | ×2 | `children` filling the claimed sidebar under a bar with `title`, which leads back to the app's navigation. | `src/frontend/components/ui/SidebarTakeover.tsx:126-144` |
| [`SidebarTakeoverSlot`](components/ui/SidebarTakeover.tsx.md#interface-SidebarTakeoverSlot) | function | ×1 | ×1 | The claimed content's place in the sidebar. | `src/frontend/components/ui/SidebarTakeover.tsx:116-123` |
| [`SidebarTool`](components/ui/snap-view/defineSnapView.ts.md#interface-SidebarTool) | interface | ×1 | ×1 |  | `src/frontend/components/ui/snap-view/defineSnapView.ts:28-33` |
| [`SidebarView`](components/ui/snap-view/SidebarView.tsx.md#interface-SidebarView) | function | ×1 | ×1 | `view` filling the left sidebar: a tool under the sidebar's own head, any other under its bar, where `onCollapse` shuts… | `src/frontend/components/ui/snap-view/SidebarView.tsx:47-61` |
| [`SnapContentLayer`](components/ui/snap-view/SnapContent.tsx.md#interface-SnapContentLayer) | function | ×1 | ×1 | The content of every open view. Rendered once, inside the providers the views need. | `src/frontend/components/ui/snap-view/SnapContent.tsx:163-172` |
| [`SnapControls`](components/ui/snap-view/SnapContent.tsx.md#interface-SnapControls) | function | ×1 | ×1 | Where a frame's bar shows the controls of view `id`. | `src/frontend/components/ui/snap-view/SnapContent.tsx:131-143` |
| [`SnapParams`](components/ui/snap-view/openViews.ts.md#interface-SnapParams) | interface | ×1 | ×2 | What a view shows; one kind shows the same `path` of the same project only once. | `src/frontend/components/ui/snap-view/openViews.ts:13-18` |
| [`SnapWindows`](components/ui/snap-view/SnapWindows.tsx.md#interface-SnapWindows) | function | ×1 | ×1 | Every floating view. `activeTabId` is the tab whose side panel takes a dropped one, `onDockInSidebar` also opens the… | `src/frontend/components/ui/snap-view/SnapWindows.tsx:207-249` |
| [`SourcePlace`](components/content/passages/sourceLines.ts.md#interface-SourcePlace) | interface | ×1 | ×1 |  | `src/frontend/components/content/passages/sourceLines.ts:8` |
| [`StatusCard`](components/ui/ListRow.tsx.md#interface-StatusCard) | function | ×1 | ×4 | The card around a `StatusCardHead` and what belongs below it; `name` is its accessible name. | `src/frontend/components/ui/ListRow.tsx:80-82` |
| [`StatusCardHead`](components/ui/ListRow.tsx.md#interface-StatusCardHead) | function | ×1 | ×2 | The line at the top of a `StatusCard`. A child of its own, since a tree draws it as its root row. | `src/frontend/components/ui/ListRow.tsx:85-87` |
| [`TREE_META_TEXT`](components/ui/TreeGuides.tsx.md#interface-TREE_META_TEXT) | constant | ×1 | ×1 | The meta columns' text: small, monospace, tabular. | `src/frontend/components/ui/TreeGuides.tsx:27` |
| [`TabView`](components/ui/snap-view/TabView.tsx.md#interface-TabView) | function | ×1 | ×1 |  | `src/frontend/components/ui/snap-view/TabView.tsx:34-39` |
| [`TopBar`](components/ui/top-bar/TopBar.tsx.md#interface-TopBar) | function | ×1 | ×1 | Single-row app toolbar floating over the workspace, so content scrolls on underneath it. | `src/frontend/components/ui/top-bar/TopBar.tsx:162-189` |
| [`TopBarFit`](components/ui/top-bar/TopBarFit.tsx.md#interface-TopBarFit) | interface | ×1 | ×1 | How a conversation bar fits against the chat column it floats over, measured by `TopBar` (`adaptive`): | `src/frontend/components/ui/top-bar/TopBarFit.tsx:17` |
| [`TopBarFitContext`](components/ui/top-bar/TopBarFit.tsx.md#interface-TopBarFitContext) | constant | ×1 | ×2 | The surrounding bar's fit; null outside a provider, where controls stay expanded. | `src/frontend/components/ui/top-bar/TopBarFit.tsx:22` |
| [`TopBarTransparent`](components/ui/top-bar/TopBar.tsx.md#interface-TopBarTransparent) | function | ×1 | ×11 | Place a control straight on the content without a backing. Hidden when empty. `ref` serves as a portal slot.… | `src/frontend/components/ui/top-bar/TopBar.tsx:201-203` |
| [`TreeActionButton`](components/ui/file-tree/FileTree.tsx.md#interface-TreeActionButton) | function | ×1 | ×5 | A sidebar row's small icon action: faint ink, brighter on hover, red on hover when `danger`. | `src/frontend/components/ui/file-tree/FileTree.tsx:138-150` |
| [`TreeContinuingGuides`](components/ui/TreeGuides.tsx.md#interface-TreeContinuingGuides) | function | ×1 | ×1 | The guides of the levels above that run on, over the full height of the enclosing `relative` box. | `src/frontend/components/ui/TreeGuides.tsx:48-50` |
| [`WindowHeader`](components/ui/FloatingWindow.tsx.md#interface-WindowHeader) | function | ×1 | ×1 | The header every floating window shares: icon, title, the window's controls, then maximize and close. | `src/frontend/components/ui/FloatingWindow.tsx:79-81` |
| [`WorktreesIcon`](components/ui/WorktreesIcon.tsx.md#interface-WorktreesIcon) | function | ×1 | ×1 | Hierarchy glyph: one node branching into three, drawn like lucide icons. | `src/frontend/components/ui/WorktreesIcon.tsx:2-16` |
| [`anchorOfLines`](components/content/passages/passage.ts.md#interface-anchorOfLines) | function | ×1 | ×1 | The whole lines `start` to `end` of `text`, null when it has none such or they are blank: nothing would find them again. | `src/frontend/components/content/passages/passage.ts:100-107` |
| [`clearComments`](components/content/passages/commentStore.ts.md#interface-clearComments) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/commentStore.ts:81-83` |
| [`closeViewsOfTab`](components/ui/snap-view/openViews.ts.md#interface-closeViewsOfTab) | function | ×1 | ×1 | Close the views docked in tab `tabId` and its own one, for a tab the user closes. | `src/frontend/components/ui/snap-view/openViews.ts:207-210` |
| [`dockInSidebar`](components/ui/snap-view/sidebarTools.ts.md#interface-dockInSidebar) | function | ×1 | ×1 | Show the open view in the left sidebar, in place of what it shows. | `src/frontend/components/ui/snap-view/sidebarTools.ts:60-66` |
| [`dockView`](components/ui/snap-view/openViews.ts.md#interface-dockView) | function | ×1 | ×1 | Show the open view in front in the side panel of tab `dock`, or in the left sidebar (`SIDEBAR_DOCK`), whose view before… | `src/frontend/components/ui/snap-view/openViews.ts:120-126` |
| [`elementOf`](components/content/passages/passageText.ts.md#interface-elementOf) | constant | ×1 | ×1 |  | `src/frontend/components/content/passages/passageText.ts:5` |
| [`findView`](components/ui/snap-view/openViews.ts.md#interface-findView) | function | ×1 | ×1 | The open view of `kind` that shows `params`. | `src/frontend/components/ui/snap-view/openViews.ts:70-72` |
| [`floatOwnView`](components/ui/snap-view/openViews.ts.md#interface-floatOwnView) | function | ×1 | ×1 | Take the view tab `owner` renders itself out of it into a window on top. Returns its id. | `src/frontend/components/ui/snap-view/openViews.ts:98-104` |
| [`floatView`](components/ui/snap-view/openViews.ts.md#interface-floatView) | function | ×1 | ×2 | Show the open view as a window on top, at `rect` or its last place. Returns its id. | `src/frontend/components/ui/snap-view/openViews.ts:114-117` |
| [`followAnchorLink`](components/content/markdown/anchors.ts.md#interface-followAnchorLink) | function | ×1 | ×1 | Click handler of a root: jumps to what the clicked link names inside it. False leaves the click to others, such as the… | `src/frontend/components/content/markdown/anchors.ts:55-63` |
| [`holdsWordsOf`](components/content/passages/passage.ts.md#interface-holdsWordsOf) | function | ×1 | ×1 | Whether `source` can be what `shown` was made from: it holds the first, the last and most of the shown words. False… | `src/frontend/components/content/passages/passage.ts:115-120` |
| [`isSidebarTool`](components/ui/snap-view/sidebarTools.ts.md#interface-isSidebarTool) | function | ×1 | ×1 | Whether the open view is one of the sidebar's tools. | `src/frontend/components/ui/snap-view/sidebarTools.ts:23-25` |
| [`linesOf`](components/content/passages/passage.ts.md#interface-linesOf) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/passage.ts:122-126` |
| [`locate`](components/content/passages/passage.ts.md#interface-locate) | function | ×1 | ×1 | Where `text` holds the passage now, null when it is gone or no single place fits best. `currentHash`: the text's, for a… | `src/frontend/components/content/passages/passage.ts:81-97` |
| [`moveComments`](components/content/passages/commentStore.ts.md#interface-moveComments) | function | ×1 | ×1 |  | `src/frontend/components/content/passages/commentStore.ts:85-90` |
| [`pdfSpotsOf`](components/content/pdf/pdfPassages.ts.md#interface-pdfSpotsOf) | function | ×1 | ×1 | The first and the last word of `range`, where SyncTeX looks up the source. | `src/frontend/components/content/pdf/pdfPassages.ts:53-61` |
| [`readPageAspects`](components/content/pdf/pdfLayout.ts.md#interface-readPageAspects) | function | ×1 | ×1 | Every page's height / width, `fallback` for pages that fail to load. | `src/frontend/components/content/pdf/pdfLayout.ts:13-22` |
| [`reconcile`](components/diagram/nestedNodes.ts.md#interface-reconcile) | function | ×1 | ×2 | Rebuild flow items from the graph, carrying over only what React Flow owns. A blind replace clears selection and drops… | `src/frontend/components/diagram/nestedNodes.ts:77-88` |
| [`relocateComments`](components/content/passages/commentStore.ts.md#interface-relocateComments) | function | ×1 | ×2 | Lets waiting comments follow their files: `relocated` answers a path's new one, or the same path. | `src/frontend/components/content/passages/commentStore.ts:109-121` |
| [`relocateViewProject`](components/ui/snap-view/openViews.ts.md#interface-relocateViewProject) | function | ×1 | ×1 | Point the views of project `oldSlug` at `newSlug`, also where the slug is part of the path. | `src/frontend/components/ui/snap-view/openViews.ts:213-219` |
| [`restoreComments`](components/content/passages/commentStore.ts.md#interface-restoreComments) | function | ×1 | ×3 | Puts `comments` back before those written since; one that is there again already is not doubled. | `src/frontend/components/content/passages/commentStore.ts:75-79` |
| [`returnClosedView`](components/ui/snap-view/openViews.ts.md#interface-returnClosedView) | function | ×1 | ×2 | Give the view tab `owner` renders itself back to it when its window was closed; one still in a window or panel stays… | `src/frontend/components/ui/snap-view/openViews.ts:195-198` |
| [`rowAndColumn`](components/content/passages/sourceLines.ts.md#interface-rowAndColumn) | function | ×1 | ×2 | A place in a text as editors count it: 0-based row and 0-based UTF-8 byte column. | `src/frontend/components/content/passages/sourceLines.ts:11-14` |
| [`selectionToMarkdown`](components/content/markdown/selectionToMarkdown.ts.md#interface-selectionToMarkdown) | function | ×1 | ×1 | Markdown for the current selection inside `root`, or null when nothing is selected. | `src/frontend/components/content/markdown/selectionToMarkdown.ts:139-148` |
| [`sourcePlaceOf`](components/content/passages/sourceLines.ts.md#interface-sourcePlaceOf) | function | ×1 | ×1 | Where `source` holds the text of `range`, null when the rendered blocks cannot be matched to it. | `src/frontend/components/content/passages/sourceLines.ts:37-55` |
| [`takeComments`](components/content/passages/commentStore.ts.md#interface-takeComments) | function | ×1 | ×1 | Takes every comment of `recipient`; `restore` puts them back before those written since. | `src/frontend/components/content/passages/commentStore.ts:68-72` |
| [`toggleToolByKey`](components/ui/snap-view/sidebarTools.ts.md#interface-toggleToolByKey) | function | ×1 | ×1 | What a tool's shortcut does: shows the tool, also in a shut or covered sidebar, or closes it when it is on screen. | `src/frontend/components/ui/snap-view/sidebarTools.ts:90-103` |
| [`toolButton`](components/ui/ToolbarButtons.tsx.md#interface-toolButton) | constant | ×1 | ×2 |  | `src/frontend/components/ui/ToolbarButtons.tsx:10` |
| [`uncoverSidebar`](components/ui/SidebarTakeover.tsx.md#interface-uncoverSidebar) | function | ×1 | ×1 | Opens a claimed sidebar on what lies under the claimed content, e.g. for a view just docked there. | `src/frontend/components/ui/SidebarTakeover.tsx:44-46` |
| [`updateComment`](components/content/passages/commentStore.ts.md#interface-updateComment) | function | ×1 | ×2 |  | `src/frontend/components/content/passages/commentStore.ts:53-55` |
| [`useConnectionRoutes`](components/diagram/useConnectionRoutes.ts.md#interface-useConnectionRoutes) | function | ×1 | ×1 | Where the connections between the live flow nodes run. The arguments may be new objects on every render. | `src/frontend/components/diagram/useConnectionRoutes.ts:226-250` |
| [`useFrameRoutes`](components/diagram/useConnectionRoutes.ts.md#interface-useFrameRoutes) | function | ×1 | ×1 | Routes for connections from left to right between cards of the same frame, by connection id in absolute coordinates. | `src/frontend/components/diagram/useConnectionRoutes.ts:326-359` |
| [`useFrontContent`](components/ui/snap-view/content.ts.md#interface-useFrontContent) | function | ×1 | ×1 | Of several `kinds` one overview opens: the view on screen that came to the front last, null without one. | `src/frontend/components/ui/snap-view/content.ts:30-37` |
| [`useIsInSidebar`](components/ui/snap-view/sidebarTools.ts.md#interface-useIsInSidebar) | function | ×1 | ×1 | Whether the view `id` lies in the left sidebar, where it is slim. | `src/frontend/components/ui/snap-view/sidebarTools.ts:28-30` |
| [`useMenuPopover`](components/ui/MenuPopover.tsx.md#interface-useMenuPopover) | function | ×1 | ×1 | Open state of a trigger plus popover menu, closed by a mousedown outside `ref` and, with `escape`, by Escape. | `src/frontend/components/ui/MenuPopover.tsx:35-46` |
| [`useOffersSidebar`](components/ui/SidebarTakeover.tsx.md#interface-useOffersSidebar) | function | ×1 | ×1 | Says that the app's sidebar is there to be claimed, for the component that draws it. | `src/frontend/components/ui/SidebarTakeover.tsx:49-54` |
| [`useOpenItem`](components/ui/snap-view/SnapContent.tsx.md#interface-useOpenItem) | function | ×1 | ×1 | Shows an item in the tabs, for a view's content, which lies outside of them. | `src/frontend/components/ui/snap-view/SnapContent.tsx:158-160` |
| [`useReportCovered`](components/ui/snap-view/content.ts.md#interface-useReportCovered) | function | ×1 | ×1 | The side panel tells whether it covers the view `id` docked in it. | `src/frontend/components/ui/snap-view/content.ts:40-46` |
| [`useSidebarTakeover`](components/ui/SidebarTakeover.tsx.md#interface-useSidebarTakeover) | function | ×1 | ×1 | The sidebar claimed while `view` is on screen and `isInFront`, null where the app has none. With `onClose` (keep it… | `src/frontend/components/ui/SidebarTakeover.tsx:73-100` |
| [`useSidebarView`](components/ui/snap-view/SidebarView.tsx.md#interface-useSidebarView) | function | ×1 | ×1 | The view docked in the left sidebar, null without one. | `src/frontend/components/ui/snap-view/SidebarView.tsx:18-20` |
| [`useUnchangedItems`](components/diagram/useUnchangedItems.ts.md#interface-useUnchangedItems) | function | ×1 | ×2 | The given items, as the objects of the render before where their content is the same; the list itself too. | `src/frontend/components/diagram/useUnchangedItems.ts:48-51` |
| [`viewTabItem`](components/ui/snap-view/defineSnapView.ts.md#interface-viewTabItem) | function | ×1 | ×1 | What a tab shows for the view, null for one only its own tab renders. | `src/frontend/components/ui/snap-view/defineSnapView.ts:43-47` |
| [`watchOpenViews`](components/ui/snap-view/openViews.ts.md#interface-watchOpenViews) | function | ×1 | ×1 | Bring back the views open before a reload and follow renamed and deleted files until the returned function runs. | `src/frontend/components/ui/snap-view/openViews.ts:237-255` |
| [`wholeWords`](components/content/passages/shownText.ts.md#interface-wholeWords) | function | ×1 | ×1 | `range` with the words it begins and ends in taken whole. | `src/frontend/components/content/passages/shownText.ts:62-69` |

**`ErrorText`** · `src/frontend/components/ui/ErrorText.tsx:5-8` · function · ×94 files · ×296 uses

```tsx
export function ErrorText({ children, className }: { children?: ReactNode; className?: string })
```

Small alert paragraph for an error message, nothing when there is none.

**`LaTeXMarkdown`** · `src/frontend/components/content/LaTeXMarkdown.tsx:13-18` · constant · ×44 files · ×74 uses

```tsx
export const LaTeXMarkdown
```

Render markdown with KaTeX math, diagrams and optional editing via `onContentChange`.

**`IconButton`** · `src/frontend/components/ui/IconButton.tsx:20-31` · function · ×31 files · ×62 uses

```tsx
export function IconButton({ icon: Icon, label, onClick, onPointerDown, disabled, danger, className }: IconButtonProps)
```

Small square icon button: quiet ink, a hover fill, a keyboard focus ring and a dimmed disabled state.

**`StatusDot`** · `src/frontend/components/ui/StatusDot.tsx:52-84` · function · ×30 files · ×39 uses

```tsx
export function StatusDot({ tone, hollow = false, large = false, share = 0, label, icon: Icon, className }: {
  tone: StatusTone; hollow?: boolean; large?: boolean; share?: number; icon?: LucideIcon; className?: string
  /** Says the state to a screen reader, where no text beside the dot does. */
  label?: string
})
```

Small state dot: faint when nothing runs, pulsing blue while something works, solid ink when it waits on the user, yellow when the user has to decide, green when done, danger on failure, pulsing yellow while finished work is reviewed or merged, a blue and a yellow pulse in turns while both go on. `hollow` draws only its ring, `large` marks a supervisor. A size in `className` wins over both sizes. `share` (0 to 1) puts a slowly turning arc of that length right around the dot, in its colour; both grow and shrink together.

**`LoadingPlaceholder`** · `src/frontend/components/ui/DocumentLoadState.tsx:23-27` · function · ×29 files · ×38 uses

```tsx
export function LoadingPlaceholder({ size = "panel" }: { size?: LoadStateSize })
```

Placeholder while a document loads; its data attribute tells the app shell's performance record that content is still missing.

**`FloatingWindow`** · `src/frontend/components/ui/FloatingWindow.tsx:175-177` · function · ×16 files · ×34 uses

```tsx
export function FloatingWindow(props: FloatingWindowProps)
```

Modal overlay with a panel centered in the app window. Backdrop click and Escape call `onClose`.

- A caller says what the window is, never how it looks: there is no class to pass
- Lies in the body, so no column or sidebar clips it, and of two windows the one opened last is on top. Leaves with its tab
- A `dialog` or `form` lies above the other windows, and the window pads its content
- Takes focus on open unless a child already focused itself, so Escape and keys reach it
- The panel fades and grows in, instantly under reduced motion
- Text fields inside are filled by the window: give one a background only to make it seamless (search bar, inline editor)

**`StatusTone`** · `src/frontend/components/ui/StatusDot.tsx:6` · type · ×12 files · ×15 uses

```tsx
export type StatusTone
```

**`StyledSelect`** · `src/frontend/components/ui/StyledSelect.tsx:27-77` · function · ×12 files · ×15 uses

```tsx
export function StyledSelect({ options, value, onChange, ariaLabel = "Select option", variant = "box", className, disabled = false, quiet = false }: StyledSelectProps)
```

Custom listbox with arrow, Home, and End key navigation. Arrows change the value directly, so the list need not be open.

**`LoadFailure`** · `src/frontend/components/ui/DocumentLoadState.tsx:8-20` · function · ×11 files · ×13 uses

```tsx
export function LoadFailure({ message, onRetry, size = "panel" }: { message: ReactNode; onRetry: () => void; size?: LoadStateSize })
```

Load error with a Retry button.

**`ViewSwitch`** · `src/frontend/components/ui/ViewSwitch.tsx:11-36` · function · ×10 files · ×15 uses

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

A segmented switch: one `aria-pressed` button per option, the one matching `value` styled `activeClass`.

**`Disclosure`** · `src/frontend/components/ui/Disclosure.tsx:52-91` · function · ×9 files · ×28 uses

```tsx
export function Disclosure({ summary, icon: Icon, actions, defaultOpen = false, onOpenChange, summaryClassName, between, children, onSelect, className, contentClassName }: DisclosureProps)
```

A row that opens and closes the content below it: a chevron that turns, `aria-expanded`, a keyboard focus ring.
The content mounts only while open, so what it loads waits until asked for.

**`FileLinks`** · `src/frontend/components/content/LaTeXMarkdown.tsx:10` · re-export · ×9 files · ×17 uses

Defined in [`src/frontend/components/content/markdown/loadRenderer.ts`](components/content/markdown/loadRenderer.ts.md#interface-FileLinks)

**`FileLinks`** · `src/frontend/components/content/markdown/loadRenderer.ts:7-11` · interface · ×9 files · ×17 uses

```ts
export interface FileLinks
```

Local file links of an agent answer: relative ones resolve against `base`, `open` shows the absolute path.

**`PlotElement`** · `src/frontend/components/content/PlotElement.tsx:104-261` · constant · ×9 files · ×11 uses

```tsx
export const PlotElement
```

Renders a figure a plot tool produced. Theme values remain defaults the model can
 override; dimensions and hover behavior are controlled by the chat host. Memoized: canvas
 pan/zoom re-renders its host every frame while the figure stays the same object.

**`defineSnapView`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:37-40` · function · ×9 files · ×19 uses

```ts
export function defineSnapView(definition: SnapViewKind): SnapViewKind
```

**`InTopBar`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:53-56` · function · ×8 files · ×26 uses

```tsx
export function InTopBar({ name, children }: { name: TopBarSlotName; children: ReactNode })
```

Renders `children` into the `name` slot, or nothing while that slot is not mounted.

**`InlineConfirm`** · `src/frontend/components/ui/InlineConfirm.tsx:12-34` · function · ×8 files · ×10 uses

```tsx
export function InlineConfirm({ question, busy, onYes, onNo }: {
  question: string
  busy?: boolean
  onYes: () => void
  onNo: () => void
})
```

One-line yes/no question: Enter on the question answers yes, Escape no, both answers are also buttons.

**`LIBRARY_CLASS`** · `src/frontend/components/ui/Library.tsx:13` · constant · ×8 files · ×8 uses

```tsx
export const LIBRARY_CLASS
```

The box around a library: the container its parts measure themselves by, on the sidebar's surface also in a window, whose own has the color of a card.

**`MenuPopover`** · `src/frontend/components/ui/MenuPopover.tsx:99-145` · function · ×8 files · ×16 uses

```tsx
export function MenuPopover({ trigger, children, className }: {
  trigger: (open: boolean, toggle: () => void) => ReactNode
  children: (open: boolean, close: () => void) => ReactNode
  className?: string
})
```

A trigger and its popover menu inside one `relative` wrapper, closed by an outside press or Escape, which puts the focus back on the trigger.

- `trigger` renders the button, `children` the menu; both get the open state, so the menu decides how it appears (conditionally, or inside `AnimatePresence`)
- The menu, the element after the trigger, fades and rises from the trigger on mount (`motion-popover` in globals.css): up from a `bottom-full` menu, down otherwise
- On close the menu stays mounted for a short fade and sink back towards the trigger (`children` still gets `true` meanwhile), instantly under reduced motion
- A downward menu without room below in its scroll container or the viewport opens upward instead

**`PRIMARY_BUTTON_CLASS`** · `src/frontend/components/ui/controlClasses.ts:5` · constant · ×7 files · ×8 uses

```ts
export const PRIMARY_BUTTON_CLASS
```

**`navigateView`** · `src/frontend/components/ui/snap-view/openViews.ts:171-175` · function · ×7 files · ×9 uses

```ts
export function navigateView(id: string, params: Partial<SnapParams>)
```

Point the view at something else of its kind; its content stays mounted.

**`showContent`** · `src/frontend/components/ui/snap-view/content.ts:16-18` · function · ×7 files · ×11 uses

```ts
export function showContent({ kind }: SnapViewKind, params: Pick<SnapParams, "path" | "title">): string
```

Show `path` of `kind` beside the tab in front, in place of what an overview opened there before. Returns the view's id.

**`AskProps`** · `src/frontend/components/content/passages/Passages.tsx:34` · interface · ×6 files · ×7 uses

```tsx
export interface AskProps
```

What an ask surface draws at the passage, `AskCard` with its own way to an answer.

**`Collapse`** · `src/frontend/components/ui/Collapse.tsx:18-38` · function · ×6 files · ×12 uses

```tsx
export function Collapse({ open, children, ...props }: CollapseProps)
```

Content that eases open and shut (height and opacity) while `open` flips, and renders nothing while closed.
Content already open on mount appears at once. Plain show and hide under reduced motion. Other props go to the content's div.

**`CommandPicker`** · `src/frontend/components/ui/CommandPicker.tsx:449-480` · function · ×6 files · ×6 uses

```tsx
export function CommandPicker<T>({ triggerLabel, triggerContent, triggerClassName, disabled, placement = "above", panelClassName, popover: controlledPopover, ...list }: PickerListProps<T> & {
  triggerLabel: string
  triggerContent: ReactNode
  triggerClassName?: string
  /** The trigger opens nothing. */
  disabled?: boolean
  placement?: "above" | "below"
  panelClassName?: string
  /** Set when the caller opens the picker itself, e.g. from a shortcut. */
  popover?: PillPopoverState
})
```

Picker behind a pill trigger: the list opens at the trigger, the preview floats over the page. See `PickerList` for the rest.

**`ErrorBoundary`** · `src/frontend/components/ui/ErrorBoundary.tsx:16-46` · class · ×6 files · ×14 uses

```tsx
export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState>
```

Catches a render error in its subtree and shows a quiet fallback: the message and a button that remounts the children.

**`FileTreeItem`** · `src/frontend/components/ui/file-tree/FileTree.tsx:44-101` · interface · ×6 files · ×26 uses

```tsx
export interface FileTreeItem<T = unknown>
```

**`Passages`** · `src/frontend/components/content/passages/Passages.tsx:68-183` · function · ×6 files · ×6 uses

```tsx
export function Passages({ root, recipient, read, documentKey, isPartial = false, scopes, onAdded, linesAt, canComment = true, isShown = true, renderAsk, onPoint }: PassagesProps)
```

**`PillTabs`** · `src/frontend/components/ui/PillTabs.tsx:49-116` · function · ×6 files · ×6 uses

```tsx
export function PillTabs<T extends string>({ options, value, onChange, tabs, className, pillClassName, disabled, quiet = false }: {
  /** `ariaLabel` names an icon-only option; `onPointerDown` starts a drag of the pill, a plain click still selects it. */
  options: readonly { value: T; label: ReactNode; ariaLabel?: string; close?: { label: string; onClick: () => void }; onPointerDown?: (event: PointerEvent<HTMLElement>) => void }[]
  value: T
  onChange: (value: T) => void
  tabs?: TabSemantics
  className?: string
  /** Overrides the pill padding, e.g. `px-2` for icon pills. */
  pillClassName?: string
  disabled?: boolean
  /** Muted text and a soft fill for the selected pill, for forms where many choices sit side by side. */
  quiet?: boolean
})
```

A row of rounded pill buttons choosing one of `options`.

- With `tabs` the row is a `tablist` of focus-ringed `tab`s controlling one panel
  - Keyboard follows the WAI-ARIA tabs pattern: only the selected tab is in the Tab order (roving tabindex)
  - ArrowRight/ArrowLeft focus and select the next/previous enabled tab, wrapping at the ends; Home/End the first/last
- Without it the pills are plain buttons
- An option with `close` gets a close button right after its pill

**`SidePanelScroll`** · `src/frontend/components/ui/SidePanel.tsx:207-286` · function · ×6 files · ×12 uses

```tsx
export function SidePanelScroll({ className, hasTopLine = true, scrollerRef: outerScrollerRef, children }: {
  className?: string
  hasTopLine?: boolean
  scrollerRef?: Ref<HTMLDivElement>
  children: ReactNode
})
```

The vertical scroll area of a sidebar, without the native scrollbar.

- Content is cut at its edges: at the top by a thin line, unless `hasTopLine` is false (nothing above it in the card), at the bottom by
  the card or the line of the section below
- A thin overlay thumb shows while hovered or scrolling and can be dragged, it takes no width from the content
- `className` styles the scrolling element (padding, gaps)
- `scrollerRef` receives the scrolling element, e.g. to save and restore `scrollTop`

**`usePillPopover`** · `src/frontend/components/ui/PillPopover.tsx:50-72` · function · ×6 files · ×6 uses

```tsx
export function usePillPopover(onClose: () => void = closeNothing): PillPopoverState
```

Open state of a `PillPopover`: a press outside its trigger and panel or Escape closes it, closing puts focus inside the panel back on the trigger, then runs `onClose`.

**`FileImage`** · `src/frontend/components/content/MissingFile.tsx:52-57` · function · ×5 files · ×5 uses

```tsx
export function FileImage({ src, name, missingClassName, alt = name, ...props }: FileMediaProps & Omit<ComponentProps<"img">, "src" | "onError">)
```

An `<img>` that shows `MissingFile` once its source fails to load.

**`LIBRARY_ICON_CLASS`** · `src/frontend/components/ui/Library.tsx:17` · constant · ×5 files · ×12 uses

```tsx
export const LIBRARY_ICON_CLASS
```

Icon buttons on a card or a section's row.

**`LibraryNote`** · `src/frontend/components/ui/Library.tsx:41-43` · function · ×5 files · ×20 uses

```tsx
export function LibraryNote({ children }: { children: ReactNode })
```

A quiet line in place of cards, e.g. "No matches".

**`LibraryPageHead`** · `src/frontend/components/ui/Library.tsx:118-125` · function · ×5 files · ×5 uses

```tsx
export function LibraryPageHead({ place, actions }: { place?: ReactNode; actions?: ReactNode })
```

The top row of a card's page: where the page belongs and its actions.

**`PickerGroup`** · `src/frontend/components/ui/CommandPicker.tsx:32` · interface · ×5 files · ×7 uses

```tsx
export interface PickerGroup<T>
```

Headed section of a picker list, `label` omitted for a list without headings.

**`PillPopover`** · `src/frontend/components/ui/PillPopover.tsx:102-183` · function · ×5 files · ×10 uses

```tsx
export function PillPopover({
  popover, triggerLabel, triggerContent, triggerClassName, disabled, label, placement = "above", align = "start", panelClassName, onKeyDown, portal, children,
}: {
  popover: PillPopoverState
  triggerLabel: string
  triggerContent: ReactNode
  triggerClassName?: string
  /** The trigger opens nothing. */
  disabled?: boolean
  label: string
  placement?: "above" | "below"
  align?: "start" | "end" | "center"
  panelClassName?: string
  onKeyDown?: (event: KeyboardEvent<HTMLDivElement>) => void
  portal?: "trigger" | "docked"
  children: ReactNode
})
```

Pill trigger toggling an animated panel above or below it, `children` fill the panel.

Attributes
----------
popover : PillPopoverState
    From `usePillPopover`, owned by the caller so its content can close the panel.
triggerLabel : string
    Accessible name of the trigger, e.g. `Model: Claude Opus 5`.
label : string
    Accessible name of the panel.
panelClassName : string | undefined
    Extra panel classes, e.g. a width.
onKeyDown : ((event: KeyboardEvent<HTMLDivElement>) => void) | undefined
    Keys pressed on the trigger or inside the panel.
portal : "trigger" | "docked" | undefined
    Set -> the panel renders in `document.body` (`fixed`, z-85), above the floating views and layers the top bar sits under.
    "trigger" -> placed at the trigger; `--panel-space` holds the height free there, for a `max-h` of a long panel.
    "docked" -> placed by `panelClassName` alone.
align : "start" | "end" | "center"
    Which trigger edge the panel lines up with: "start" (default) its left, "end" its right, for a trigger at the right of a bar.
    "center" -> centred on the trigger, clamped inside the viewport; needs `portal="trigger"`.

**`QUIET_BUTTON_CLASS`** · `src/frontend/components/ui/controlClasses.ts:7` · constant · ×5 files · ×9 uses

```ts
export const QUIET_BUTTON_CLASS
```

**`Switch`** · `src/frontend/components/ui/Switch.tsx:9-25` · function · ×5 files · ×5 uses

```tsx
export function Switch({ label, checked, onToggle, disabled = false }: { label: string; checked: boolean; onToggle: () => void; disabled?: boolean })
```

An on/off switch. Off: a recessed track (paper under surface-elevated). On: a filled ink track with a paper knob,
readable in both themes.

**`TopBarSlotProvider`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:24-32` · function · ×5 files · ×10 uses

```tsx
export function TopBarSlotProvider({ children }: { children: ReactNode })
```

A scope of top-bar slots: consumers below see only the slots registered inside it, so a nested provider hides the outer ones.

**`closeView`** · `src/frontend/components/ui/snap-view/openViews.ts:183-187` · function · ×5 files · ×5 uses

```ts
export function closeView(id: string)
```

Close the view's window or panel; what it shows stays.

**`useIsContentShown`** · `src/frontend/components/ui/snap-view/content.ts:49-58` · function · ×5 files · ×5 uses

```ts
export function useIsContentShown(id: string): boolean
```

Whether the view `id` can be seen: false beside a tab that is not in front or behind another tab of the side panel, where it need not refresh.

**`useIsToolShown`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:33-38` · function · ×5 files · ×5 uses

```ts
export function useIsToolShown(id: string): boolean
```

Whether the tool's view `id` can be seen: false in a collapsed sidebar or a tab that is not in front, where it need not refresh.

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

Labelled form control: a small caption above `children`.

**`FileTree`** · `src/frontend/components/ui/file-tree/FileTree.tsx:199-466` · function · ×4 files · ×6 uses

```tsx
export function FileTree<T>({ items, controller, label, loading, create, headerActions, renderBeforeItem, onMoveToRoot, hidesLabel, labelAction }: FileTreeProps<T>)
```

Render every hierarchy level with the same indentation, disclosure, selection and action rules.

**`FloatingPicker`** · `src/frontend/components/ui/CommandPicker.tsx:537-546` · function · ×4 files · ×4 uses

```tsx
export function FloatingPicker<T>({ onClose, panelClassName, ...list }: PickerListProps<T> & { onClose: () => void; panelClassName?: string })
```

Picker opened without a trigger (a shortcut): the list docks under the top bar's left end, `onClose` ends it. See `PickerList`.

**`HtmlFrame`** · `src/frontend/components/content/HtmlFrame.tsx:95-136` · function · ×4 files · ×4 uses

```tsx
export function HtmlFrame({ html, title, maxHeightPx = DEFAULT_MAX_HEIGHT_PX, isFilling = false, bridge, onScriptError }: HtmlFrameProps)
```

**`ICON_BUTTON_CLASS`** · `src/frontend/components/ui/controlClasses.ts:9` · constant · ×4 files · ×5 uses

```ts
export const ICON_BUTTON_CLASS
```

**`LazyPdfViewer`** · `src/frontend/components/content/LazyPdfViewer.tsx:10-13` · constant · ×4 files · ×4 uses

```tsx
export const LazyPdfViewer
```

The single lazy entry point into PdfViewer and PdfPages. It lives in its own
module on purpose: a dynamic import is only code-split and client-only while
nothing static pulls the target module in, so re-exporting this from
PdfViewer.tsx itself would drag react-pdf and pdf.js into every importer's
server bundle.

**`LibraryScroll`** · `src/frontend/components/ui/Library.tsx:36-38` · function · ×4 files · ×10 uses

```tsx
export function LibraryScroll({ children }: { children: ReactNode })
```

The scrolling part below the search or a page's head.

**`LibrarySearch`** · `src/frontend/components/ui/Library.tsx:25-33` · function · ×4 files · ×4 uses

```tsx
export function LibrarySearch({ label, query, onQuery, actions }: { label: string; query: string; onQuery: (query: string) => void; actions?: ReactNode })
```

The search line with the library's `actions` at its right.

**`LibrarySection`** · `src/frontend/components/ui/Library.tsx:46-62` · function · ×4 files · ×10 uses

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

**`PdfDocument`** · `src/frontend/components/content/pdf/pdfLayout.ts:3` · type · ×4 files · ×7 uses

```ts
export type PdfDocument
```

**`PopoverSelector`** · `src/frontend/components/ui/PopoverSelector.tsx:75-168` · function · ×4 files · ×4 uses

```tsx
export function PopoverSelector<T>({
  triggerLabel, triggerContent, triggerClassName, label, categories, itemKey, isSelected, renderItem, onSelect,
  onReorderCategories, footer, switcher, headerAction, view, emptyText = "Nothing to select", placement = "above", panelClassName, onClose,
}: PopoverSelectorProps<T>)
```

**`ROW_SWITCH_CLASSES`** · `src/frontend/components/ui/ViewSwitch.tsx:4-8` · constant · ×4 files · ×4 uses

```tsx
export const ROW_SWITCH_CLASSES
```

The look of a switch in the row of a sidebar: text alone, the chosen option brighter.

**`SEPARATOR`** · `src/frontend/components/ui/ToolbarButtons.tsx:8` · constant · ×4 files · ×9 uses

```tsx
export const SEPARATOR
```

**`SidePanel`** · `src/frontend/components/ui/SidePanel.tsx:135-187` · function · ×4 files · ×8 uses

```tsx
export function SidePanel({ side, open, width, onWidthChange, maxWidth = MAX_WIDTH, onShut, sheet, label, className, children, ref }: {
  side: Side
  open: boolean
  /** Open width in px. */
  width: number
  onWidthChange?: (width: number) => void
  maxWidth?: number
  /** Runs once the closing animation ended, when the content can no longer be seen. */
  onShut?: () => void
  /** Set: a bottom sheet instead of a side card, `side`, `width` and `onWidthChange` then do nothing. */
  sheet?: PanelSheet
  /** Accessible name of the panel landmark. */
  label?: string
  className?: string
  children: ReactNode
  ref?: Ref<HTMLElement>
})
```

A sidebar card floating at the `side` edge of the window, the app's one sidebar shape.

- Opens and closes by easing its width, the gutter to the edge and its opacity follow, the content slides with the edge
- Stays mounted while closed (state, scroll position and Neovim survive), then inert and hidden from assistive tech;
  `onShut` lets the owner stop costly content once it can no longer be seen
- `onWidthChange` makes the inner edge a drag handle between `MIN_WIDTH` and `maxWidth`, the owner keeps the width
- `sheet` lays it out as a bottom sheet as wide as its parent; it may come and go, the content stays mounted.
  Its top 44 px pull it down: what is to be pressed there needs `relative z-20`
- Scrolling content goes in a `SidePanelScroll`
- An area of its own for the find bar (`lib/findInPage.ts`)

**`TopBarPill`** · `src/frontend/components/ui/top-bar/TopBar.tsx:194-198` · function · ×4 files · ×41 uses

```tsx
export function TopBarPill({ children, ref }: { children?: ReactNode; ref?: Ref<HTMLDivElement>; raised?: boolean })
```

Group controls on a raised surface: the composer's fill and depth, no outline. Hidden when empty. `ref` serves as a portal slot.

**`TopBarSlot`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:35-39` · function · ×4 files · ×44 uses

```tsx
export function TopBarSlot({ name, children }: { name: TopBarSlotName; children: (ref: RefCallback<HTMLElement>) => ReactNode })
```

Registers the element `children` puts `ref` on as the `name` slot of the nearest provider.

**`VisualOutputs`** · `src/frontend/components/content/VisualActions.tsx:31-33` · function · ×4 files · ×8 uses

```tsx
export function VisualOutputs({ children }: { children: ReactNode })
```

Marks `children` as the output of a chat or thread, whose visuals can be saved.

**`commentsFor`** · `src/frontend/components/content/passages/commentStore.ts:32-39` · function · ×4 files · ×6 uses

```ts
export function commentsFor(recipient: string): readonly PassageComment[]
```

**`openSnapView`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:60-62` · function · ×4 files · ×4 uses

```ts
export function openSnapView({ kind }: SnapViewKind, params: SnapParams, rect?: SnapRect): string
```

Show the view as a window on top, wherever it was open before; `rect` places it. Returns its id.

**`openViews`** · `src/frontend/components/ui/snap-view/openViews.ts:50` · constant · ×4 files · ×6 uses

```ts
export const openViews
```

**`useReportPreview`** · `src/frontend/components/ui/CommandPicker.tsx:106-109` · function · ×4 files · ×4 uses

```tsx
export function useReportPreview(hasContent: boolean): void
```

Tell the picker around a preview that loads by itself that the preview shows its content.

**`useShownContent`** · `src/frontend/components/ui/snap-view/content.ts:21-24` · function · ×4 files · ×4 uses

```ts
export function useShownContent({ kind }: Pick<SnapViewKind, "kind">): string | null
```

The `path` of `kind` last opened beside the tab in front or in a window, null without one.

**`useTopBarFit`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:24-26` · function · ×4 files · ×4 uses

```tsx
export function useTopBarFit(): TopBarFit | null
```

**`COMPOSER_ICON_BUTTON`** · `src/frontend/components/ui/ComposerMicButton.tsx:10` · constant · ×3 files · ×3 uses

```tsx
export const COMPOSER_ICON_BUTTON
```

Round icon button of the composer's action row, e.g. its "+" and tools menus.

**`EditorPage`** · `src/frontend/components/ui/EditorPage.tsx:15-37` · function · ×3 files · ×6 uses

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

**`EditorProperty`** · `src/frontend/components/ui/EditorPage.tsx:40-47` · function · ×3 files · ×26 uses

```tsx
export function EditorProperty({ label, children }: { label: string; children: ReactNode })
```

One property on a line: its name and the control that changes it.

**`ElevatedContainer`** · `src/frontend/components/ui/ElevatedContainer.tsx:24-45` · function · ×3 files · ×8 uses

```tsx
export function ElevatedContainer({ hoverLift = false, className, children, ref, ...props }: ElevatedContainerProps)
```

A surface whose background climbs one `ELEVATION_LADDER` rung per nesting level.

**`ElevationProvider`** · `src/frontend/components/ui/ElevatedContainer.tsx:13-15` · function · ×3 files · ×6 uses

```tsx
export function ElevationProvider({ base = 0, children }: { base?: number; children: React.ReactNode })
```

Reset the nesting level for the outermost `ElevatedContainer`s below: to zero (--paper), or to `base`.

**`FIELD_CLASS`** · `src/frontend/components/ui/controlClasses.ts:3` · constant · ×3 files · ×7 uses

```ts
export const FIELD_CLASS
```

**`InlineText`** · `src/frontend/components/ui/InlineText.tsx:33-143` · function · ×3 files · ×6 uses

```tsx
export function InlineText({ value, label, multiline, renderValue, startEditing, onOpen, withReason, onSave, onDone, className }: InlineTextProps)
```

Text edited in place: a click or Enter opens the editor, Enter or leaving saves, Esc cancels.

**`LibraryCard`** · `src/frontend/components/ui/Library.tsx:75-115` · function · ×3 files · ×4 uses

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
  /** What it opens is on screen beside the library: its title is brighter than the others. Left out for a card on its own, which is always bright and has a box. */
  isShown?: boolean
  onOpen: () => void
})
```

An entry that opens something as a whole: title, summary and a quiet last line. In a list it has no box, on its own it is a card.

- `control` always shows at its top right: a state or a switch
- `actions` show on hover or focus: in the line of `footer`, which has their space until then, or without one beside the title, where it is kept

**`ListRow`** · `src/frontend/components/ui/ListRow.tsx:51-77` · function · ×3 files · ×4 uses

```tsx
export function ListRow({ title, mark, meta, end, note, actions = [], label, hint, isShown = false, isMuted = false, onOpen, className }: ListRowProps)
```

**`MissingFile`** · `src/frontend/components/content/MissingFile.tsx:16-27` · function · ×3 files · ×3 uses

```tsx
export function MissingFile({ name, fontSize = 12, className }: { name: string; fontSize?: number; className?: string })
```

Says that the file `name` is missing, in place of its content.

- Sized in em: `fontSize` (px) scales it as a whole, e.g. in canvas units
- Phrasing content only, markdown shows it inside a paragraph

**`OpenView`** · `src/frontend/components/ui/snap-view/openViews.ts:20-34` · interface · ×3 files · ×5 uses

```ts
export interface OpenView extends SnapParams
```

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

Icon button toggling the panel on `side`: its close icon while `open`, its open icon otherwise.

**`SessionCard`** · `src/frontend/components/ui/SessionCard.tsx:22-38` · function · ×3 files · ×3 uses

```tsx
export function SessionCard({ title, mark, place, at, now, snippet }: SessionCardProps)
```

**`Skeleton`** · `src/frontend/components/ui/Skeleton.tsx:7-16` · function · ×3 files · ×3 uses

```tsx
export function Skeleton({ className }: SkeletonProps)
```

**`SnapViewKind`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:8-26` · interface · ×3 files · ×3 uses

```ts
export interface SnapViewKind
```

**`WholeOutput`** · `src/frontend/components/content/WholeOutput.tsx:12-20` · function · ×3 files · ×6 uses

```tsx
export function WholeOutput({ text, shortened, children }: {
  text: string
  shortened: ShortenedOutput | undefined
  children: (text: string) => ReactNode
})
```

**`commentsMessage`** · `src/frontend/components/content/passages/passage.ts:162-169` · function · ×3 files · ×3 uses

```ts
export function commentsMessage(comments: readonly PassageComment[]): string
```

`comments` as one message to an agent.

It never starts with a note: one starting with `/` or `!` would run as a command.

**`loadMarkdownRenderer`** · `src/frontend/components/content/markdown/loadRenderer.ts:52-55` · function · ×3 files · ×3 uses

```ts
export function loadMarkdownRenderer(): void
```

Load the renderer unless it is there; a load that failed is tried again by the next call.

**`snapViewKind`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:50-52` · function · ×3 files · ×4 uses

```ts
export function snapViewKind(kind: string): SnapViewKind | undefined
```

The definition of an open view, undefined for one stored by a version that had another kind.

**`useDetachDrag`** · `src/frontend/components/ui/snap-view/detachDrag.ts:79-124` · function · ×3 files · ×4 uses

```ts
export function useDetachDrag({ subject, id }: { subject: string; id?: string }, onDetach: (rect: SnapRect) => string | null | Promise<string | null>): (event: ReactPointerEvent<HTMLElement>) => void
```

The press handler of a handle that takes a view out of its place; `onDetach` opens its window at the given place once it popped free, and answers the view's id or null.

- `id` is the open view's, undefined for one that shows only in a tab of its own
- Unmounting or another `subject` (what the handle takes out was deleted or renamed elsewhere) before that ends the drag without detaching

**`useDiagramDetail`** · `src/frontend/components/diagram/useDiagramDetail.ts:24` · constant · ×3 files · ×3 uses

```ts
export const useDiagramDetail
```

The detail level of the surrounding `DiagramSurface`, `full` outside of one.

**`useFileTree`** · `src/frontend/components/ui/file-tree/useFileTree.ts:25-49` · function · ×3 files · ×3 uses

```ts
export function useFileTree({ storageKey, defaultExpanded = [] }: { storageKey?: string; defaultExpanded?: readonly string[] } = {}): FileBranchController
```

Share persisted expansion across mounted tabs without activating their contents.

**`useLoadFailure`** · `src/frontend/components/content/MissingFile.tsx:35-41` · function · ×3 files · ×3 uses

```tsx
export function useLoadFailure(source: string | undefined)
```

Whether loading `source` failed, as reported through `onError`.

**`useProjectFilter`** · `src/frontend/components/ui/CommandPicker.tsx:491-514` · function · ×3 files · ×3 uses

```tsx
export function useProjectFilter(projects: readonly string[], extras: readonly string[] = [])
```

Project filter of a picker: "All", then `projects` in the order given (most recently used first), then `extras` (views that are no
project, e.g. an archive), Tab / Shift+Tab cycles it.

- `active`: the chosen project or extra, null for All (also when the chosen one is gone)
- `bar`: the row to pass as the picker's `header`, its active entry kept centered; null while there is only one project and no extra
- `onKeyDown`: handles Tab / Shift+Tab, call it from the picker's `onKeyDown`
- `reset`: back to All

**`useSendComments`** · `src/frontend/components/content/passages/useSendComments.ts:10-31` · function · ×3 files · ×3 uses

```ts
export function useSendComments(recipient: string, { prepare, submit, onError }: {
  prepare?: () => Promise<void>
  submit: (message: string) => Promise<boolean>
  onError: (message: string | null) => void
})
```

`prepare` runs first, e.g. to save the text the lines count in; `submit` answers whether the agent has the message.

**`useTopBarSlot`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:42-44` · function · ×3 files · ×9 uses

```tsx
export function useTopBarSlot(name: TopBarSlotName): HTMLElement | null
```

The element registered as the `name` slot, null while none is mounted.

**`visualTitle`** · `src/frontend/components/content/visualFiles.ts:11` · constant · ×3 files · ×3 uses

```ts
export const visualTitle
```

`name` as the user gave it.

**`ArchitectureIcon`** · `src/frontend/components/ui/ArchitectureIcon.tsx:2-14` · function · ×2 files · ×2 uses

```tsx
export function ArchitectureIcon({ className }: { className?: string })
```

Layered-plane glyph: a gridded top layer over two plain ones, drawn like lucide icons.

**`AskCard`** · `src/frontend/components/content/passages/PassageCards.tsx:60-98` · function · ×2 files · ×2 uses

```tsx
export function AskCard({ answer: { answer, isStreaming, error, ask, stop }, onClose, ...card }: CardProps & { answer: PassageAnswer })
```

Asks and shows the answer in place; another question may follow, the card stays until it is closed.

**`AssistantChat`** · `src/frontend/components/content/AssistantChat.tsx:147-205` · function · ×2 files · ×2 uses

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

Message list and composer of an assistant chat. `renderActions` adds controls under finished replies, not under failed ones. `surfaceClassName` lifts user messages off their host.

**`BARRIER_TOP`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:47` · constant · ×2 files · ×2 uses

```tsx
export const BARRIER_TOP
```

The barrier mode of the top bar: a surface below it starts here, as `top-*`, `pt-*` and in px: the bar's bottom (3.5 + 2.5 rem/4)
plus the 14 px gap the bar keeps above itself. Pages keep `PAGE_GUTTER` (the sidebar's 20 px) to the sides and the bottom.
The classes stay literals, Tailwind cannot read computed ones.

**`BoardColumn`** · `src/frontend/components/ui/BoardColumn.tsx:28-48` · function · ×2 files · ×4 uses

```tsx
export function BoardColumn({ title, titleAs: Title = "span", count, countExtra, marker, action, bodyProps, children, footer, className, ...frameProps }: BoardColumnProps)
```

Kanban column: an elevated frame with a quiet title, its count (hidden and the title dimmed when empty) and an optional action over a scrolling card list.

**`ComposerEditorHandle`** · `src/frontend/components/ui/ComposerEditor.tsx:34-39` · interface · ×2 files · ×2 uses

```tsx
export interface ComposerEditorHandle
```

What owners of the editor reach through its ref.

**`ComposerMicButton`** · `src/frontend/components/ui/ComposerMicButton.tsx:21-51` · function · ×2 files · ×2 uses

```tsx
export function ComposerMicButton({ value, onValueChange, disabled }: { value: string; onValueChange: (value: string) => void; disabled?: boolean })
```

Dictation toggle that writes into `value`.

- Mic starts recording, the button turns into stop
- While recording, a panel above the composer card streams the transcript, settled words normal and tentative ones faint; nothing enters `value` yet
- `disabled` blocks starting only: a running recording can always be stopped
- Stop transcribes the last segment and appends the whole transcript to `value`
- The panel is positioned against the card, whose class is `relative`

**`ConfirmDialog`** · `src/frontend/components/ui/Dialog.tsx:15-46` · function · ×2 files · ×2 uses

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

A yes/no question in a dialog window: Enter confirms (unless on Cancel), Escape and the backdrop cancel.

- A press on it counts as inside for the menu or picker that asked, which stays open

**`ConnectionStatus`** · `src/frontend/components/ui/ConnectionStatus.tsx:16-25` · function · ×2 files · ×2 uses

```tsx
export function ConnectionStatus({ className }: { className?: string })
```

The connection state as a small status line: dot and word, nothing while the backend is reachable.

**`DataTable`** · `src/frontend/components/ui/DataTable.tsx:52-111` · function · ×2 files · ×2 uses

```tsx
export function DataTable<R extends Row>({ rows, columns, sort: initialSort, filter = false, onRowClick }: DataTableProps<R>)
```

**`DiagramCard`** · `src/frontend/components/diagram/DiagramCard.tsx:25-42` · function · ×2 files · ×4 uses

```tsx
export function DiagramCard({ kind, header, selected = false, emphasis = "normal", className, children, ...domProps }: DiagramCardProps)
```

**`DiagramLine`** · `src/frontend/components/diagram/DiagramLine.tsx:65-102` · function · ×2 files · ×3 uses

```tsx
export function DiagramLine({ points, shape = "elbow", emphasis = "normal", selected = false, pattern = "solid", isActive = false, color, arrow = true, label, labelAbove, isLabelEdited = false, children }: DiagramLineProps)
```

**`DiagramSurface`** · `src/frontend/components/diagram/DiagramSurface.tsx:69-131` · function · ×2 files · ×3 uses

```tsx
export function DiagramSurface<FlowNode extends Node, FlowEdge extends Edge>({
  nodes, edges, mode, framing, autoFit = false, hostScale, label, toolbar, children, ref, onNodesChange, ...flowProps
}: DiagramSurfaceProps<FlowNode, FlowEdge>)
```

A diagram on a canvas to pan and zoom; fills its parent's box.

**`DiagramSurfaceHandle`** · `src/frontend/components/diagram/DiagramSurface.tsx:25-37` · interface · ×2 files · ×2 uses

```tsx
export interface DiagramSurfaceHandle<FlowNode extends Node = Node, FlowEdge extends Edge = Edge>
```

**`EditorSection`** · `src/frontend/components/ui/EditorPage.tsx:50-57` · function · ×2 files · ×4 uses

```tsx
export function EditorSection({ name, actions, children }: { name: string; actions?: ReactNode; children: ReactNode })
```

A part of the content under a quiet name.

**`FileVideo`** · `src/frontend/components/content/MissingFile.tsx:60-64` · function · ×2 files · ×2 uses

```tsx
export function FileVideo({ src, name, missingClassName, ...props }: FileMediaProps & Omit<ComponentProps<"video">, "src" | "onError">)
```

A `<video>` that shows `MissingFile` once its source fails to load.

**`LIBRARY_CARD_CLASS`** · `src/frontend/components/ui/Library.tsx:15` · constant · ×2 files · ×2 uses

```tsx
export const LIBRARY_CARD_CLASS
```

The surface of a card, for one that is no `LibraryCard`, e.g. a text edited in place.

**`LibraryCards`** · `src/frontend/components/ui/Library.tsx:65-67` · function · ×2 files · ×6 uses

```tsx
export function LibraryCards({ label, children }: { label?: string; children: ReactNode })
```

The cards of a section, each in an `<li>`: one below the other in the sidebar, in columns in a wide window. Only space parts them.

**`Meter`** · `src/frontend/components/ui/Meter.tsx:2-6` · function · ×2 files · ×2 uses

```tsx
export function Meter({ percent }: { percent: number })
```

Hairline bar filled to `percent`, in muted ink.

**`PDF_SCOPES`** · `src/frontend/components/content/pdf/pdfPassages.ts:22-31` · constant · ×2 files · ×2 uses

```ts
export const PDF_SCOPES: PassageScopes
```

**`PdfPageBox`** · `src/frontend/components/content/PdfViewer.tsx:37` · type · ×2 files · ×2 uses

```tsx
export type PdfPageBox
```

Page layout set by the parent: page `width`, and the scroller's px above the first page and below the last.

**`PdfReveal`** · `src/frontend/components/content/PdfViewer.tsx:40` · type · ×2 files · ×2 uses

```tsx
export type PdfReveal
```

A spot to bring into view: `y` PDF points down from the top of 1-based `page`, or the middle of the first text line of the page holding one of `words`. A new `key` reveals it again.

**`PdfWord`** · `src/frontend/components/content/pdf/pdfText.ts:13` · type · ×2 files · ×2 uses

```ts
export type PdfWord
```

The word at a double-clicked spot: its `text` (empty when none), the 0-based `offset` of the clicked character in it and its 0-based `occurrence` among the equal words of its rendered line.

**`Placement`** · `src/frontend/components/ui/TreeGuides.tsx:30` · interface · ×2 files · ×7 uses

```tsx
export interface Placement
```

Where a row sits in the tree: its depth, whether it is its parent's last child, and which guides of the levels above run on.

**`PlotDraft`** · `src/frontend/components/content/PlotDraft.tsx:7-13` · function · ×2 files · ×2 uses

```tsx
export function PlotDraft({ url, name }: { url: string; name: string })
```

**`RENDER_WIDTH`** · `src/frontend/components/content/pdf/pdfLayout.ts:7` · constant · ×2 files · ×2 uses

```ts
export const RENDER_WIDTH
```

Max render width in px, and vertical gap between pages in px.

**`ROOT_PLACEMENT`** · `src/frontend/components/ui/TreeGuides.tsx:32` · constant · ×2 files · ×3 uses

```tsx
export const ROOT_PLACEMENT: Placement
```

**`ReadPassage`** · `src/frontend/components/content/passages/Passages.tsx:23-29` · interface · ×2 files · ×2 uses

```tsx
export interface ReadPassage
```

What a surface knows about a selected range.

**`ResizeEdges`** · `src/frontend/components/ui/columnResize.tsx:72-82` · function · ×2 files · ×2 uses

```tsx
export function ResizeEdges({ onResizeStart }: { onResizeStart?: ResizeStart })
```

Drag strips on a card's side edges, lit on hover like the sidebars' (`SidePanel`); the card's wrapper must be `relative`.

**`ResizeStart`** · `src/frontend/components/ui/columnResize.tsx:13` · type · ×2 files · ×2 uses

```tsx
export type ResizeStart
```

**`RowAction`** · `src/frontend/components/ui/ListRow.tsx:15-21` · interface · ×2 files · ×2 uses

```tsx
export interface RowAction
```

**`SESSION_TEXT_WIDTH`** · `src/frontend/components/ui/SessionCard.tsx:7` · constant · ×2 files · ×2 uses

```tsx
export const SESSION_TEXT_WIDTH
```

Widest its lines get, one value so their edges line up.

**`SelectedPassage`** · `src/frontend/components/content/passages/Passages.tsx:31` · interface · ×2 files · ×3 uses

```tsx
export interface SelectedPassage extends ReadPassage
```

**`SnapRect`** · `src/frontend/components/ui/snap-view/openViews.ts:10` · interface · ×2 files · ×3 uses

```ts
export interface SnapRect
```

**`SnapSlot`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:53-70` · function · ×2 files · ×2 uses

```tsx
export function SnapSlot({ id, isFront = false, className }: { id: string; isFront?: boolean; className?: string })
```

Where the content of view `id` shows. Of several, the one `isFront` or else the one mounted last holds it; when that one goes, the next takes over.

**`Spinner`** · `src/frontend/components/ui/PageChrome.tsx:7-13` · function · ×2 files · ×4 uses

```tsx
export function Spinner({ label }: { label: string })
```

Centered loading indicator of a window's content.

**`TREE_LABEL_TEXT`** · `src/frontend/components/ui/TreeGuides.tsx:25` · constant · ×2 files · ×4 uses

```tsx
export const TREE_LABEL_TEXT
```

A row's label text; the caller adds its ink.

**`TREE_LINE_HEIGHT_PX`** · `src/frontend/components/ui/TreeGuides.tsx:16` · constant · ×2 files · ×5 uses

```tsx
export const TREE_LINE_HEIGHT_PX
```

One line of a row.

**`TREE_ROW`** · `src/frontend/components/ui/TreeGuides.tsx:23` · constant · ×2 files · ×2 uses

```tsx
export const TREE_ROW
```

A row's frame: `relative` for its guides, a hover tint and a keyboard focus ring.

**`ToolButton`** · `src/frontend/components/ui/ToolbarButtons.tsx:13-24` · function · ×2 files · ×5 uses

```tsx
export function ToolButton({ icon: Icon, label, active = false, toggle = false, ...props }: {
  icon: LucideIcon
  label: string
  active?: boolean
  toggle?: boolean
} & Omit<ButtonHTMLAttributes<HTMLButtonElement>, "aria-label" | "aria-pressed" | "className" | "children">)
```

Icon-only toolbar button. `active` styles it as the selected tool, `toggle` also reports that as aria-pressed.

**`TopBarExtra`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:32-40` · function · ×2 files · ×6 uses

```tsx
export function TopBarExtra({ collapsed, children }: { collapsed: boolean; children: ReactNode })
```

Part of a control that collapses when the bar is short of room (`collapsed`). `TopBar` reads its natural and its current width,
so it knows what collapsing would gain without having to expand it first.

**`TreeChevron`** · `src/frontend/components/ui/TreeGuides.tsx:53-55` · function · ×2 files · ×3 uses

```tsx
export function TreeChevron({ isOpen }: { isOpen: boolean })
```

A chevron that turns while its row is open.

**`TreeLead`** · `src/frontend/components/ui/TreeGuides.tsx:79-107` · function · ×2 files · ×3 uses

```tsx
export function TreeLead({ placement, mark, hasChildrenShown = false, chevron, lineHeight = TREE_LINE_HEIGHT_PX }: {
  placement: Placement
  mark?: ReactNode
  hasChildrenShown?: boolean
  chevron?: ReactNode
  lineHeight?: number
})
```

A row's tree marks, placed over the whole row: the guides of the levels above, the elbow into its mark slot, the
guide down to its children, its `mark` (a TreeMark), and an optional `chevron` after the mark (its box also covers
the mark, as a toggle's hit area).

**`TreeMark`** · `src/frontend/components/ui/TreeGuides.tsx:58-72` · function · ×2 files · ×6 uses

```tsx
export function TreeMark({ depth, lineHeight = TREE_LINE_HEIGHT_PX, label, className, children }: {
  depth: number
  lineHeight?: number
  label?: string
  className?: string
  children: ReactNode
})
```

A row's mark (a status glyph, a chevron), centred in the slot at `depth`; with `label` it is an image of that name.

**`TreeMeta`** · `src/frontend/components/ui/TreeGuides.tsx:121-134` · function · ×2 files · ×4 uses

```tsx
export function TreeMeta<Key extends string>({ columns, texts, cell, style }: {
  columns: readonly TreeMetaColumn<Key>[]
  texts?: Record<Key, ReactNode>
  cell: string
  style?: CSSProperties
})
```

A row's meta values, or the columns' headers when `texts` is omitted, right-aligned in their columns.
`cell` names the box (`data-cell`); `style` places it, e.g. its height or grid cell.

**`TreeMetaColumn`** · `src/frontend/components/ui/TreeGuides.tsx:110` · interface · ×2 files · ×2 uses

```tsx
export interface TreeMetaColumn<Key extends string = string>
```

A right-aligned meta column: its key, its header and its width in characters of the meta text.

**`UndoRedoButtons`** · `src/frontend/components/ui/ToolbarButtons.tsx:27-40` · function · ×2 files · ×2 uses

```tsx
export function UndoRedoButtons({ onUndo, onRedo, canUndo, canRedo, separator }: {
  onUndo: () => void
  onRedo: () => void
  canUndo: boolean
  canRedo: boolean
  separator?: ReactNode
})
```

Undo and Redo, with `separator` between them.

**`childPlacement`** · `src/frontend/components/ui/TreeGuides.tsx:34-37` · function · ×2 files · ×7 uses

```tsx
export function childPlacement(parent: Placement, isLast: boolean): Placement
```

**`floatViewsOfTab`** · `src/frontend/components/ui/snap-view/openViews.ts:201-204` · function · ×2 files · ×2 uses

```ts
export function floatViewsOfTab(tabId: string)
```

Show the views docked in tab `tabId` as windows, for one that goes without the user closing it; its own view goes with it.

**`frameFontSize`** · `src/frontend/components/content/MissingFile.tsx:30-32` · function · ×2 files · ×2 uses

```tsx
export function frameFontSize(width: number): number
```

`fontSize` for a frame `width` canvas units wide: it scales with the frame, so it reads at any zoom that shows the frame whole.

**`frontTab`** · `src/frontend/components/ui/snap-view/content.ts:13` · constant · ×2 files · ×2 uses

```ts
export const frontTab
```

Id of the tab in front, null before there is one.

**`isDiagramPath`** · `src/frontend/components/content/visualFiles.ts:8` · constant · ×2 files · ×2 uses

```ts
export const isDiagramPath
```

**`isPlotPath`** · `src/frontend/components/content/visualFiles.ts:7` · constant · ×2 files · ×4 uses

```ts
export const isPlotPath
```

**`isRemoveRowKey`** · `src/frontend/components/ui/CommandPicker.tsx:185-189` · function · ×2 files · ×2 uses

```tsx
export function isRemoveRowKey(event: KeyboardEvent<HTMLInputElement>): boolean
```

A bare Delete with the search caret at its end (before that it edits the search): the key that removes the highlighted row.

**`neighbourKey`** · `src/frontend/components/ui/CommandPicker.tsx:192-195` · function · ×2 files · ×2 uses

```tsx
export function neighbourKey(list: PickerKeyContext, key: string): string | undefined
```

The row after `key` in `list`, the one before it at the end: where the highlight goes once `key`'s row is removed.

**`nestCards`** · `src/frontend/components/diagram/nestedNodes.ts:33-50` · function · ×2 files · ×2 uses

```ts
export function nestCards<Card extends NestableCard, Content extends object>(cards: readonly Card[], contentOf: (card: Card) => Content): Array<Content & NodePlacement>
```

React Flow nodes for the cards, parents before their children; `contentOf` gives what placement does not decide, such as `type` and `data`.

**`openSidebarTool`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:79-87` · function · ×2 files · ×2 uses

```ts
export function openSidebarTool(tool: SnapViewKind, path: string)
```

Show the tool at `path`: where it is open already, else in the sidebar, which it opens.

**`ownedViewId`** · `src/frontend/components/ui/snap-view/openViews.ts:93-95` · function · ×2 files · ×2 uses

```ts
export function ownedViewId(kind: string, owner: string): string
```

Id of the view of `kind` tab `owner` renders itself, open or not.

**`passageText`** · `src/frontend/components/content/passages/passageText.ts:21-30` · function · ×2 files · ×2 uses

```ts
export function passageText(range: Range, container: HTMLElement): string | null
```

The text of `range`, the current selection, when it lies in `container`; a triple click's range may end at the start of whatever follows it.

**`readPdfPassage`** · `src/frontend/components/content/pdf/pdfPassages.ts:34-39` · function · ×2 files · ×2 uses

```ts
export function readPdfPassage(range: Range, document: PassageDocument): ReadPassage | null
```

The selected text when it lies on one page.

**`returnView`** · `src/frontend/components/ui/snap-view/openViews.ts:190-192` · function · ×2 files · ×3 uses

```ts
export function returnView(id: string)
```

Give the view back to the tab that owns it, which shows it in full again.

**`roundedPageClip`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:61-64` · function · ×2 files · ×2 uses

```tsx
export function roundedPageClip(width: string, { roundBottom = true, radius = "var(--radius-2xl)" }: { roundBottom?: boolean; radius?: string } = {}): string
```

`clip-path` of a box that pages or cards scroll through beneath the floating top bar: cut to a centered `width` (CSS length)
with rounded corners, so what scrolls past the box's top edge vanishes behind a rounded edge. Shared by the workbench's rendered
pane and the conversation column, so both look the same; `roundBottom` false keeps the bottom corners square, `radius` matches
the corners to what scrolls through (the conversation's cards).

**`sidebarTakeover`** · `src/frontend/components/ui/SidebarTakeover.tsx:24` · constant · ×2 files · ×3 uses

```tsx
export const sidebarTakeover
```

**`surfaceClass`** · `src/frontend/components/ui/PillPopover.tsx:20` · constant · ×2 files · ×2 uses

```tsx
export const surfaceClass
```

Raised card look shared by the panel and anything shown beside it.

**`textStartPx`** · `src/frontend/components/ui/TreeGuides.tsx:40` · constant · ×2 files · ×8 uses

```tsx
export const textStartPx
```

Where a row's text starts after `slots` mark-wide slots (its mark, a chevron).

**`useAltKeyPicker`** · `src/frontend/components/ui/CommandPicker.tsx:520-534` · function · ×2 files · ×2 uses

```tsx
export function useAltKeyPicker(key: string, enabled = true): { open: boolean; show: () => void; close: () => void }
```

Open state of a `FloatingPicker`: Alt+`key` (only modifier, not from a terminal) toggles it in the active tab while `enabled`.
A tab sent to the background closes it, and so does another tab coming to the front of the app's chrome.

**`useAssistantChat`** · `src/frontend/components/content/AssistantChat.tsx:75-102` · function · ×2 files · ×2 uses

```tsx
export function useAssistantChat(model: string, systemPrompt: string): AssistantChatState
```

Stateless-backend chat: the whole history and `systemPrompt` go with every turn.

**`useColumnWidth`** · `src/frontend/components/ui/columnResize.tsx:67-69` · function · ×2 files · ×2 uses

```tsx
export function useColumnWidth(): { width: number; startResize: ResizeStart }
```

The chat column width, shared by every chat and Pi session: the `[data-chat-column]` box, never narrower than its default.

**`useComments`** · `src/frontend/components/content/passages/commentStore.ts:128-130` · function · ×2 files · ×2 uses

```ts
export function useComments(recipient: string): readonly PassageComment[]
```

**`useHasTopBarSlot`** · `src/frontend/components/ui/top-bar/TopBarSlots.tsx:47-50` · function · ×2 files · ×2 uses

```tsx
export function useHasTopBarSlot(...names: TopBarSlotName[]): boolean
```

Whether every one of `names` has a mounted slot, for layouts that differ when their controls live in the top bar.

**`useInlineRename`** · `src/frontend/components/ui/file-tree/useInlineRename.ts:20-30` · function · ×2 files · ×2 uses

```ts
export function useInlineRename()
```

Which row of a tree is being renamed: one at a time, by a `key` unique across the trees showing it.

- `renameOf` gives a row's `FileTreeItem.rename`, `start` begins a rename from outside (F2, a menu)

**`useOneShotStream`** · `src/frontend/components/content/AssistantChat.tsx:105-123` · function · ×2 files · ×2 uses

```tsx
export function useOneShotStream(model: string, { appendErrors }: { appendErrors: boolean })
```

One streamed reply to a single question. A failed stream's message is the last line of `text` with `appendErrors`, otherwise `error`.

**`usePathTree`** · `src/frontend/components/ui/file-tree/useFileTree.ts:64-84` · function · ×2 files · ×2 uses

```ts
export function usePathTree(storageKey?: string): FileBranchController & { expanded: ReadonlySet<string> }
```

Expansion for path-keyed trees: everything starts collapsed, and collapsing a folder collapses its contents.
With `storageKey` the open folders are kept in `localStorage` (a device setting, `lib/settings/deviceSettings.ts`).

**`BARRIER_PAD`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:48` · constant · ×1 files · ×2 uses

```tsx
export const BARRIER_PAD
```

**`BARRIER_TOP_PX`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:49` · constant · ×1 files · ×2 uses

```tsx
export const BARRIER_TOP_PX
```

**`BarButton`** · `src/frontend/components/ui/snap-view/SnapBar.tsx:11-17` · function · ×1 files · ×1 uses

```tsx
export function BarButton({ icon: Icon, label, onClick, isPressed }: { icon: LucideIcon; label: string; onClick: () => void; isPressed?: boolean })
```

A button of the bar, drawn like the delete button of an image on the canvas.

**`COMPOSER_CARD_CLASS`** · `src/frontend/components/ui/Composer.tsx:19` · constant · ×1 files · ×1 uses

```tsx
export const COMPOSER_CARD_CLASS
```

The composer's card around its draft and action row. It floats over the turns on a color level of its own (`--composer`), with a hairline and a soft shadow.

**`COMPOSER_ICON_BUTTON`** · `src/frontend/components/ui/Composer.tsx:11` · re-export · ×1 files · ×1 uses

Defined in [`src/frontend/components/ui/ComposerMicButton.tsx`](components/ui/ComposerMicButton.tsx.md#interface-COMPOSER_ICON_BUTTON)

**`CardMeta`** · `src/frontend/components/ui/ContainerCard.tsx:9-25` · function · ×1 files · ×1 uses

```tsx
export function CardMeta({ stage, lead, trailing, trailingLabel }: {
  stage?: { label: string; failed: boolean }
  /** What kind the card is, before the stage. */
  lead?: ReactNode
  /** Preformatted spend at the right, e.g. tokens and cost. */
  trailing?: string | null
  trailingLabel: string
})
```

A container's meta line: its stage and spend on a quiet line under the title and the description toggle.

**`Composer`** · `src/frontend/components/ui/Composer.tsx:39-84` · function · ×1 files · ×2 uses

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
  busy?: boolean
  canSend?: boolean
  /** Runs before the editor's own paste, preventing it takes the paste over. */
  onPaste?: (event: ClipboardEvent<HTMLElement>) => void
  leading?: ReactNode
  children?: ReactNode
})
```

Message card: growing draft editor over an action row with dictation and send/stop.

- Enter (or Ctrl+Enter, Alt+Enter) submits, Shift+Enter adds a line
- `leading` adds action-row controls on the left
- `busy` shows a spinner instead of send, e.g. while an attachment is extracted
- `canSend` defaults to a non-blank `value`
- `children` render at the card's top, for overlays like a completion menu

**`ComposerEditor`** · `src/frontend/components/ui/ComposerEditor.tsx:59-161` · constant · ×1 files · ×1 uses

```tsx
export const ComposerEditor
```

A growing markdown editor for a composer's draft, scrolling past `MAX_HEIGHT_PX`.

**`ComposerSendButton`** · `src/frontend/components/ui/Composer.tsx:87-107` · function · ×1 files · ×1 uses

```tsx
export function ComposerSendButton({ isStreaming, busy, ready, hasFollowUp = false, onStop, onSend }: { isStreaming?: boolean; busy?: boolean; ready: boolean; hasFollowUp?: boolean; onStop?: () => void; onSend: () => void })
```

Stop while streaming, a spinner while `busy`, send otherwise; `ready` already includes "not disabled". `hasFollowUp` names Alt+Enter in the tooltip.

**`Container`** · `src/frontend/components/ui/ContainerCard.tsx:31-75` · function · ×1 files · ×4 uses

```tsx
export function Container({ label, icon, count, description, meta, defaultOpen, actions, aside, className, onSelect, children }: {
  label: string
  /** Indicator above the title, e.g. what kind of thing the card is. */
  icon?: ReactNode
  count: string
  description: ReactNode
  meta: ReactNode
  defaultOpen: boolean
  /** Controls at the title row's right, shown on hover or focus. */
  actions?: ReactNode
  /** Drawn under the title row, e.g. a delete confirmation. */
  aside?: ReactNode
  className?: string
  /** Without `children`: the title row is a button that calls it, e.g. to open a detail elsewhere. */
  onSelect?: () => void
  children?: ReactNode
})
```

A card-shaped container in a column. Top to bottom: the title row (a button that opens and closes the container:
title left, truncating, `count` right), the description toggle, the meta line, then while open its content.

**`DEFAULT_DRAG_KIND`** · `src/frontend/components/ui/file-tree/FileTree.tsx:121` · constant · ×1 files · ×1 uses

```tsx
export const DEFAULT_DRAG_KIND
```

**`DataTableColumn`** · `src/frontend/components/ui/DataTable.tsx:12-18` · interface · ×1 files · ×2 uses

```tsx
export interface DataTableColumn<R extends Row = Row>
```

**`DiagramConnection`** · `src/frontend/components/diagram/useConnectionRoutes.ts:24-30` · interface · ×1 files · ×3 uses

```ts
export interface DiagramConnection
```

**`DiagramDetail`** · `src/frontend/components/diagram/useDiagramDetail.ts:10` · type · ×1 files · ×1 uses

```ts
export type DiagramDetail
```

- `full`: text at its normal size is readable
- `compact`: only a title and one or two marks stay readable
- `minimal`: no text is readable, show a state mark or colour only

**`DiagramDetails`** · `src/frontend/components/diagram/DiagramDetails.tsx:93-136` · function · ×1 files · ×2 uses

```tsx
export function DiagramDetails({ children, details, title, actions, onClose, label, focusAfterClose }: DiagramDetailsProps): ReactElement
```

Lays a diagram out with the details of what is selected; fills its parent's box.

**`EDITOR_INPUT_CLASS`** · `src/frontend/components/ui/EditorPage.tsx:12` · constant · ×1 files · ×4 uses

```tsx
export const EDITOR_INPUT_CLASS
```

A text field of the page, without a box.

**`EDITOR_TITLE_CLASS`** · `src/frontend/components/ui/EditorPage.tsx:13` · constant · ×1 files · ×1 uses

```tsx
export const EDITOR_TITLE_CLASS
```

**`FALLBACK_SIZE`** · `src/frontend/components/diagram/nestedNodes.ts:9` · constant · ×1 files · ×1 uses

```ts
export const FALLBACK_SIZE
```

The size of a card React Flow has not measured yet, and of a card's first render.

**`FRAME_RADIUS_PX`** · `src/frontend/components/ui/snap-view/frame.ts:5` · constant · ×1 files · ×1 uses

```ts
export const FRAME_RADIUS_PX
```

Corner radius in px.

**`FRAME_RESIZE_TICKS`** · `src/frontend/components/ui/snap-view/frame.ts:3` · constant · ×1 files · ×1 uses

```ts
export const FRAME_RESIZE_TICKS
```

Corner ticks, in a 16 px box at the bottom right.

**`FileTreeCreateChoice`** · `src/frontend/components/ui/file-tree/FileTree.tsx:21-29` · interface · ×1 files · ×1 uses

```tsx
export interface FileTreeCreateChoice
```

A second input of a create form, e.g. the branch a new worktree starts from.

**`FindBar`** · `src/frontend/components/ui/FindBar.tsx:63-429` · function · ×1 files · ×1 uses

```tsx
export function FindBar()
```

Mount once per page. Enter and Shift+Enter step through the hits, Escape closes.

**`InSnapBar`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:146-149` · function · ×1 files · ×2 uses

```tsx
export function InSnapBar({ id, children }: { id: string; children: ReactNode })
```

Renders `children` into the bar of the frame view `id` lies in, nothing while it has none.

**`LazyPdfPages`** · `src/frontend/components/content/LazyPdfViewer.tsx:15-18` · constant · ×1 files · ×1 uses

```tsx
export const LazyPdfPages
```

**`LineRange`** · `src/frontend/components/content/passages/passage.ts:27` · interface · ×1 files · ×1 uses

```ts
export interface LineRange
```

1-based and inclusive.

**`MAX_ZOOM`** · `src/frontend/components/diagram/useSurfaceCamera.ts:23` · constant · ×1 files · ×1 uses

```ts
export const MAX_ZOOM
```

**`MIN_ZOOM`** · `src/frontend/components/diagram/useSurfaceCamera.ts:22` · constant · ×1 files · ×1 uses

```ts
export const MIN_ZOOM
```

The zoom range at a host scale of 1; a surface's limits are these times its `hostScale`.

**`NO_TOP_BAR_FIT`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:19` · constant · ×1 files · ×1 uses

```tsx
export const NO_TOP_BAR_FIT: TopBarFit
```

**`NestableCard`** · `src/frontend/components/diagram/nestedNodes.ts:11-19` · interface · ×1 files · ×2 uses

```ts
export interface NestableCard
```

**`OpenItemProvider`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:155` · constant · ×1 files · ×2 uses

```tsx
export const OpenItemProvider
```

Gives the views that fill a tab what `SnapContentLayer` gives the others.

**`Outline`** · `src/frontend/components/content/markdown/Outline.tsx:30-57` · function · ×1 files · ×1 uses

```tsx
export function Outline({ root }: { root: RefObject<HTMLDivElement | null> })
```

**`OwnSnapContent`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:103-125` · function · ×1 files · ×2 uses

```tsx
export function OwnSnapContent({ id, isInFrame, children }: { id: string; isInFrame: boolean; children: ReactNode })
```

Content of the view `id` that the calling tab renders itself, so it keeps the tab's contexts and state wherever it shows.

- The tab renders a `SnapSlot` for it too, which shows it while no frame does
- `isInFrame` tells whether one does: only then it is a box with its own keys

**`PAGE_CLASS`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:53` · constant · ×1 files · ×1 uses

```tsx
export const PAGE_CLASS
```

The look of a page (Neovim, the rendered file) on a barrier surface: rounded, raised, clipping what scrolls inside it.

**`PAGE_GAP`** · `src/frontend/components/content/pdf/pdfLayout.ts:8` · constant · ×1 files · ×1 uses

```ts
export const PAGE_GAP
```

**`PAGE_GUTTER`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:50` · constant · ×1 files · ×1 uses

```tsx
export const PAGE_GUTTER
```

**`PAGE_SIDE_GAP`** · `src/frontend/components/content/pdf/pdfLayout.ts:10` · constant · ×1 files · ×1 uses

```ts
export const PAGE_SIDE_GAP
```

Gap left and right of a fitted page. The scroller reserves its scrollbar gutter on both edges, so the page stays centered

**`PDF_OPTIONS`** · `src/frontend/components/content/pdf/pdfjsWorker.ts:8` · constant · ×1 files · ×1 uses

```ts
export const PDF_OPTIONS
```

`options` of every react-pdf `Document`: one object, since a changed identity reloads the document.

**`PICKER_PANEL_RADIUS_PX`** · `src/frontend/components/ui/CommandPicker.tsx:29` · constant · ×1 files · ×1 uses

```tsx
export const PICKER_PANEL_RADIUS_PX
```

Corner radius of `PICKER_PANEL_CLASS` (rounded-2xl), a tab previewed in the window is clipped to it.

**`PUT_AWAY`** · `src/frontend/components/ui/snap-view/openViews.ts:39` · constant · ×1 files · ×1 uses

```ts
export const PUT_AWAY
```

`dockedIn` of a tab's own view that shows nowhere: closing it would lose what the tab holds in it, e.g. unsaved text.

**`PassageActions`** · `src/frontend/components/content/passages/PassageActions.tsx:20-34` · function · ×1 files · ×1 uses

```tsx
export function PassageActions({ bounds, onAsk, onComment }: { bounds: DOMRect; onAsk?: () => void; onComment?: () => void })
```

**`PassageComment`** · `src/frontend/components/content/passages/passage.ts:29-44` · interface · ×1 files · ×1 uses

```ts
export interface PassageComment
```

**`PdfViewer`** · `src/frontend/components/content/PdfViewer.tsx:76-464` · function · ×1 files · ×2 uses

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
  onPageRendered,
  pageBox,
  onPageDoubleClick,
  reveal,
}: {
  url: string
  onPageAspect?: (ratio: number) => void
  initialPage?: number
  onPageChange?: (page: number) => void
  topInset?: number
  renderPageOverlay?: (page: number, pageWidth: number, pageCount: number) => ReactNode
  onScrollerChange?: (scroller: HTMLDivElement | null) => void
  documentKey?: string
  onPageRendered?: (url: string) => void
  pageBox?: PdfPageBox
  onPageDoubleClick?: (page: number, x: number, y: number, word: PdfWord) => void
  reveal?: PdfReveal
})
```

PDF viewer with zoom and page tracking.

- `topInset` px of the viewer sit under a floating bar: pages start below it and scroll on underneath
- `renderPageOverlay` draws over each page, unclipped, given the page's rendered width in px and the document's page count
- `onScrollerChange` hands out the scrolling element, e.g. for pointer input over the pages
- Controls show only while the pointer is near them
- `documentKey` names the document apart from its `url`: a new `url` under the same key loads behind the shown pages and swaps in once its pages near the viewport have drawn, keeping zoom and scroll position, while a new key starts over
- `onPageRendered` gets the shown url each time one of its pages finished drawing, or failed to, and when a new url swaps in
- `pageBox` sets the page width and the space around the pages, e.g. to line them up with a neighboring pane
- `onPageDoubleClick` gets the double-clicked page, the spot on it in PDF points from its top-left corner at any zoom, and the word the double-click selected there, else the page's word nearest the spot (empty when none is near), with the clicked character's offset in it and its occurrence on its rendered line
- `reveal` scrolls its spot to a third of the scroller's height once the document has laid out and marks it briefly, a new `key` repeats it
- Only pages near the viewport hold a canvas, the rest are sized placeholders

**`PreviewControls`** · `src/frontend/components/ui/CommandPicker.tsx:247-250` · function · ×1 files · ×2 uses

```tsx
export function PreviewControls({ children }: { children: ReactNode })
```

The clickable part of a picker's preview, which lets the pointer through elsewhere: a press on it keeps the picker open and its search focused.

**`SIDEBAR_CARD_CLASS`** · `src/frontend/components/ui/SidePanel.tsx:33` · constant · ×1 files · ×1 uses

```tsx
export const SIDEBAR_CARD_CLASS
```

Look of a sidebar card, shared by every floating card that should read as a sidebar (the picker's finder too): the cards' fill, the panel shadow.

**`SIDEBAR_DOCK`** · `src/frontend/components/ui/snap-view/openViews.ts:37` · constant · ×1 files · ×1 uses

```ts
export const SIDEBAR_DOCK
```

`dockedIn` of the view in the left sidebar.

**`SaveAsModal`** · `src/frontend/components/ui/SaveAsModal.tsx:23-55` · function · ×1 files · ×1 uses

```tsx
export function SaveAsModal({ open, onClose, onSave, title = "Save Chat", icon = Save, error }: SaveAsModalProps)
```

Modal with one text input; Enter submits the trimmed value.

**`SendStopButton`** · `src/frontend/components/content/AssistantChat.tsx:126-144` · function · ×1 files · ×1 uses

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

Stop button while streaming, otherwise the send button.

**`SidebarHead`** · `src/frontend/components/ui/snap-view/SidebarView.tsx:23-44` · function · ×1 files · ×1 uses

```tsx
export function SidebarHead({ hasTools, onCollapse }: { hasTools: boolean; onCollapse: () => void })
```

The sidebar's top row. A docked tool is taken out by its button or by dragging the row.

**`SidebarTakeoverContent`** · `src/frontend/components/ui/SidebarTakeover.tsx:126-144` · function · ×1 files · ×2 uses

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

**`SidebarTakeoverSlot`** · `src/frontend/components/ui/SidebarTakeover.tsx:116-123` · function · ×1 files · ×1 uses

```tsx
export function SidebarTakeoverSlot({ host }: { host: HTMLElement })
```

The claimed content's place in the sidebar.

**`SidebarTool`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:28-33` · interface · ×1 files · ×1 uses

```ts
export interface SidebarTool
```

**`SidebarView`** · `src/frontend/components/ui/snap-view/SidebarView.tsx:47-61` · function · ×1 files · ×1 uses

```tsx
export function SidebarView({ view, onCollapse }: { view: OpenView; onCollapse: () => void })
```

`view` filling the left sidebar: a tool under the sidebar's own head, any other under its bar, where `onCollapse` shuts the sidebar.

**`SnapContentLayer`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:163-172` · function · ×1 files · ×1 uses

```tsx
export function SnapContentLayer({ onOpenItem = openNothing }: { onOpenItem?: (item: WorkspaceItem) => void })
```

The content of every open view. Rendered once, inside the providers the views need.

**`SnapControls`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:131-143` · function · ×1 files · ×1 uses

```tsx
export function SnapControls({ id }: { id: string })
```

Where a frame's bar shows the controls of view `id`.

**`SnapParams`** · `src/frontend/components/ui/snap-view/openViews.ts:13-18` · interface · ×1 files · ×2 uses

```ts
export interface SnapParams
```

What a view shows; one kind shows the same `path` of the same project only once.

**`SnapWindows`** · `src/frontend/components/ui/snap-view/SnapWindows.tsx:207-249` · function · ×1 files · ×1 uses

```tsx
export function SnapWindows({ activeTabId, onOpenAsTab, onDockInSidebar, onDocked }: { activeTabId: string | null; onOpenAsTab: (view: OpenView) => void; onDockInSidebar: (view: OpenView) => void; onDocked?: (view: OpenView) => void })
```

Every floating view. `activeTabId` is the tab whose side panel takes a dropped one, `onDockInSidebar` also opens the sidebar, `onDocked` hears of both.

**`SourcePlace`** · `src/frontend/components/content/passages/sourceLines.ts:8` · interface · ×1 files · ×1 uses

```ts
export interface SourcePlace extends LineRange
```

**`StatusCard`** · `src/frontend/components/ui/ListRow.tsx:80-82` · function · ×1 files · ×4 uses

```tsx
export function StatusCard({ name, children }: { name: string; children: ReactNode })
```

The card around a `StatusCardHead` and what belongs below it; `name` is its accessible name.

**`StatusCardHead`** · `src/frontend/components/ui/ListRow.tsx:85-87` · function · ×1 files · ×2 uses

```tsx
export function StatusCardHead(row: Omit<ListRowProps, "className">)
```

The line at the top of a `StatusCard`. A child of its own, since a tree draws it as its root row.

**`TREE_META_TEXT`** · `src/frontend/components/ui/TreeGuides.tsx:27` · constant · ×1 files · ×1 uses

```tsx
export const TREE_META_TEXT
```

The meta columns' text: small, monospace, tabular.

**`TabView`** · `src/frontend/components/ui/snap-view/TabView.tsx:34-39` · function · ×1 files · ×1 uses

```tsx
export function TabView({ item }: { item: WorkspaceItem })
```

**`TopBar`** · `src/frontend/components/ui/top-bar/TopBar.tsx:162-189` · function · ×1 files · ×1 uses

```tsx
export function TopBar({ left, center, right, raised = false, adaptive = false, isShown = true, onFit }: {
  left?: ReactNode
  center?: ReactNode
  right?: ReactNode
  raised?: boolean
  adaptive?: boolean
  /** Whether its tab is the one on screen: that bar is the CSS anchor `--top-bar`, which the find bar hangs below. */
  isShown?: boolean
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
keep their places. Only when a side outgrows its half does the middle move over. Such a bar is a size container: below 620 px its
gaps tighten, and its caller hides what can be spared (`@max-[620px]:hidden`), so nothing overlaps beside an open side panel.

`adaptive` (a conversation's bar) fits the bar against the cards under it, see `TopBarFit`, and reports it to `onFit`:
1. Nothing covers the column: the bar floats as it is.
2. Names would: the model name and the context collapse and the pills get a brighter fill (`data-fit="compact"`).
3. Even collapsed they would: the bar keeps only its pills, in full and without a card behind them (`data-fit="card"`).
   The surface below starts under the bar and the column clips its cards there with an edge rounded like their corners, so nothing scrolls under the controls.

**`TopBarFit`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:17` · interface · ×1 files · ×1 uses

```tsx
export interface TopBarFit
```

How a conversation bar fits against the chat column it floats over, measured by `TopBar` (`adaptive`):
- `left` / `right`: the full model name / context readout would cover the column, so they collapse (the model's icon, the share `15%`)
- `card`: even collapsed they would cover it, so the bar becomes a composer-style card above the content and shows everything in full

**`TopBarFitContext`** · `src/frontend/components/ui/top-bar/TopBarFit.tsx:22` · constant · ×1 files · ×2 uses

```tsx
export const TopBarFitContext
```

The surrounding bar's fit; null outside a provider, where controls stay expanded.

**`TopBarTransparent`** · `src/frontend/components/ui/top-bar/TopBar.tsx:201-203` · function · ×1 files · ×11 uses

```tsx
export function TopBarTransparent({ children, ref, fitIgnore = false }: { children?: ReactNode; ref?: Ref<HTMLDivElement>; fitIgnore?: boolean })
```

Place a control straight on the content without a backing. Hidden when empty. `ref` serves as a portal slot. `fitIgnore` marks one that is invisible until hovered, so `TopBar` does not count its room.

**`TreeActionButton`** · `src/frontend/components/ui/file-tree/FileTree.tsx:138-150` · function · ×1 files · ×5 uses

```tsx
export function TreeActionButton({ icon: Icon, label, onClick, disabled, danger }: {
  icon: ElementType
  /** Accessible name, the button has no visible text. */
  label: string
  onClick: () => void
  disabled?: boolean
  danger?: boolean
})
```

A sidebar row's small icon action: faint ink, brighter on hover, red on hover when `danger`.

**`TreeContinuingGuides`** · `src/frontend/components/ui/TreeGuides.tsx:48-50` · function · ×1 files · ×1 uses

```tsx
export function TreeContinuingGuides({ continues }: { continues: readonly boolean[] })
```

The guides of the levels above that run on, over the full height of the enclosing `relative` box.

**`WindowHeader`** · `src/frontend/components/ui/FloatingWindow.tsx:79-81` · function · ×1 files · ×1 uses

```tsx
export function WindowHeader(props: WindowHeaderProps)
```

The header every floating window shares: icon, title, the window's controls, then maximize and close.

- `FloatingWindow` renders it for a window with a `title`
- Content that owns what the header shows renders it itself. Outside a window it has no close button

**`WorktreesIcon`** · `src/frontend/components/ui/WorktreesIcon.tsx:2-16` · function · ×1 files · ×1 uses

```tsx
export function WorktreesIcon({ className }: { className?: string })
```

Hierarchy glyph: one node branching into three, drawn like lucide icons.

**`anchorOfLines`** · `src/frontend/components/content/passages/passage.ts:100-107` · function · ×1 files · ×1 uses

```ts
export function anchorOfLines(text: string, { start, end }: LineRange): PassageAnchor | null
```

The whole lines `start` to `end` of `text`, null when it has none such or they are blank: nothing would find them again.

**`clearComments`** · `src/frontend/components/content/passages/commentStore.ts:81-83` · function · ×1 files · ×1 uses

```ts
export function clearComments(recipient: string)
```

**`closeViewsOfTab`** · `src/frontend/components/ui/snap-view/openViews.ts:207-210` · function · ×1 files · ×1 uses

```ts
export function closeViewsOfTab(tabId: string)
```

Close the views docked in tab `tabId` and its own one, for a tab the user closes.

**`dockInSidebar`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:60-66` · function · ×1 files · ×1 uses

```ts
export function dockInSidebar(id: string)
```

Show the open view in the left sidebar, in place of what it shows.

**`dockView`** · `src/frontend/components/ui/snap-view/openViews.ts:120-126` · function · ×1 files · ×1 uses

```ts
export function dockView(id: string, dock: string)
```

Show the open view in front in the side panel of tab `dock`, or in the left sidebar (`SIDEBAR_DOCK`), whose view before it floats again.

**`elementOf`** · `src/frontend/components/content/passages/passageText.ts:5` · constant · ×1 files · ×1 uses

```ts
export const elementOf
```

**`findView`** · `src/frontend/components/ui/snap-view/openViews.ts:70-72` · function · ×1 files · ×1 uses

```ts
export function findView(kind: string, { path, projectSlug }: SnapParams): OpenView | undefined
```

The open view of `kind` that shows `params`.

**`floatOwnView`** · `src/frontend/components/ui/snap-view/openViews.ts:98-104` · function · ×1 files · ×1 uses

```ts
export function floatOwnView(kind: string, owner: string, params: SnapParams, rect?: SnapRect): string
```

Take the view tab `owner` renders itself out of it into a window on top. Returns its id.

**`floatView`** · `src/frontend/components/ui/snap-view/openViews.ts:114-117` · function · ×1 files · ×2 uses

```ts
export function floatView(id: string, rect?: SnapRect): string
```

Show the open view as a window on top, at `rect` or its last place. Returns its id.

**`followAnchorLink`** · `src/frontend/components/content/markdown/anchors.ts:55-63` · function · ×1 files · ×1 uses

```ts
export function followAnchorLink(event: MouseEvent<Element>): boolean
```

Click handler of a root: jumps to what the clicked link names inside it. False leaves the click to others, such as the root around it.

**`holdsWordsOf`** · `src/frontend/components/content/passages/passage.ts:115-120` · function · ×1 files · ×1 uses

```ts
export function holdsWordsOf(source: string, shown: string): boolean
```

Whether `source` can be what `shown` was made from: it holds the first, the last and most of the shown words. False with too few words to tell by.

**`isSidebarTool`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:23-25` · function · ×1 files · ×1 uses

```ts
export function isSidebarTool(view: OpenView): boolean
```

Whether the open view is one of the sidebar's tools.

**`linesOf`** · `src/frontend/components/content/passages/passage.ts:122-126` · function · ×1 files · ×1 uses

```ts
export function linesOf(text: string, from: number, to: number): LineRange
```

**`locate`** · `src/frontend/components/content/passages/passage.ts:81-97` · function · ×1 files · ×1 uses

```ts
export function locate(text: string, { quote, before, after, at, hash }: PassageAnchor, currentHash = textHash(text)): number | null
```

Where `text` holds the passage now, null when it is gone or no single place fits best. `currentHash`: the text's, for a caller that looks for many.

**`moveComments`** · `src/frontend/components/content/passages/commentStore.ts:85-90` · function · ×1 files · ×1 uses

```ts
export function moveComments(from: string, to: string)
```

**`pdfSpotsOf`** · `src/frontend/components/content/pdf/pdfPassages.ts:53-61` · function · ×1 files · ×1 uses

```ts
export function pdfSpotsOf(range: Range): PdfSpot[]
```

The first and the last word of `range`, where SyncTeX looks up the source.

**`readPageAspects`** · `src/frontend/components/content/pdf/pdfLayout.ts:13-22` · function · ×1 files · ×1 uses

```ts
export async function readPageAspects(pdf: PdfDocument, fallback: number): Promise<number[]>
```

Every page's height / width, `fallback` for pages that fail to load.

**`reconcile`** · `src/frontend/components/diagram/nestedNodes.ts:77-88` · function · ×1 files · ×2 uses

```ts
export function reconcile<T extends { id: string }>(current: T[], next: T[]): T[]
```

Rebuild flow items from the graph, carrying over only what React Flow owns. A
blind replace clears selection and drops measurements on every edit, making
edges jump and handles fade mid-interaction. Merging the other way round is
just as wrong: it would keep keys the rebuilt item deliberately omits, e.g. a
stale `parentId` after a node is dropped out of its frame.

**`relocateComments`** · `src/frontend/components/content/passages/commentStore.ts:109-121` · function · ×1 files · ×2 uses

```ts
export function relocateComments(relocated: (path: string) => string)
```

Lets waiting comments follow their files: `relocated` answers a path's new one, or the same path.

**`relocateViewProject`** · `src/frontend/components/ui/snap-view/openViews.ts:213-219` · function · ×1 files · ×1 uses

```ts
export function relocateViewProject(oldSlug: string, newSlug: string)
```

Point the views of project `oldSlug` at `newSlug`, also where the slug is part of the path.

**`restoreComments`** · `src/frontend/components/content/passages/commentStore.ts:75-79` · function · ×1 files · ×3 uses

```ts
export function restoreComments(recipient: string, comments: readonly PassageComment[])
```

Puts `comments` back before those written since; one that is there again already is not doubled.

**`returnClosedView`** · `src/frontend/components/ui/snap-view/openViews.ts:195-198` · function · ×1 files · ×2 uses

```ts
export function returnClosedView(owner: string)
```

Give the view tab `owner` renders itself back to it when its window was closed; one still in a window or panel stays there.

**`rowAndColumn`** · `src/frontend/components/content/passages/sourceLines.ts:11-14` · function · ×1 files · ×2 uses

```ts
export function rowAndColumn(text: string, offset: number): [number, number]
```

A place in a text as editors count it: 0-based row and 0-based UTF-8 byte column.

**`selectionToMarkdown`** · `src/frontend/components/content/markdown/selectionToMarkdown.ts:139-148` · function · ×1 files · ×1 uses

```ts
export function selectionToMarkdown(selection: Selection, root: HTMLElement): string | null
```

Markdown for the current selection inside `root`, or null when nothing is selected.

**`sourcePlaceOf`** · `src/frontend/components/content/passages/sourceLines.ts:37-55` · function · ×1 files · ×1 uses

```ts
export function sourcePlaceOf(markdownRoot: HTMLElement, source: string, range: Range): SourcePlace | null
```

Where `source` holds the text of `range`, null when the rendered blocks cannot be matched to it.

**`takeComments`** · `src/frontend/components/content/passages/commentStore.ts:68-72` · function · ×1 files · ×1 uses

```ts
export function takeComments(recipient: string): { comments: readonly PassageComment[]; restore: () => void }
```

Takes every comment of `recipient`; `restore` puts them back before those written since.

**`toggleToolByKey`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:90-103` · function · ×1 files · ×1 uses

```ts
export function toggleToolByKey(tool: SnapViewKind)
```

What a tool's shortcut does: shows the tool, also in a shut or covered sidebar, or closes it when it is on screen.

**`toolButton`** · `src/frontend/components/ui/ToolbarButtons.tsx:10` · constant · ×1 files · ×2 uses

```tsx
export const toolButton
```

**`uncoverSidebar`** · `src/frontend/components/ui/SidebarTakeover.tsx:44-46` · function · ×1 files · ×1 uses

```tsx
export function uncoverSidebar()
```

Opens a claimed sidebar on what lies under the claimed content, e.g. for a view just docked there.

**`updateComment`** · `src/frontend/components/content/passages/commentStore.ts:53-55` · function · ×1 files · ×2 uses

```ts
export function updateComment(recipient: string, id: string, change: Partial<Omit<PassageComment, "id">>)
```

**`useConnectionRoutes`** · `src/frontend/components/diagram/useConnectionRoutes.ts:226-250` · function · ×1 files · ×1 uses

```ts
export function useConnectionRoutes(nodes: readonly RoutableNode[], connections: readonly DiagramConnection[]): ConnectionRoutes
```

Where the connections between the live flow nodes run. The arguments may be new objects on every render.

A connection whose bend just changed keeps its last route until one through the new bend arrives.

**`useFrameRoutes`** · `src/frontend/components/diagram/useConnectionRoutes.ts:326-359` · function · ×1 files · ×1 uses

```ts
export function useFrameRoutes(cards: readonly NestableCard[], connections: readonly DiagramConnection[], framePadding: number): Routes
```

Routes for connections from left to right between cards of the same frame, by connection id in absolute coordinates.

- An open frame is an obstacle like any card for its siblings; its contents are routed apart
- Routes are kept relative to their frame, so a frame that moves as a whole is not routed again
- `framePadding`: the free space above and below a frame's contents, which its routes may use but not leave
- Connections to one card end in a shared trunk that branches to their sources
- Until a route past the cards arrives, a connection steps around them

**`useFrontContent`** · `src/frontend/components/ui/snap-view/content.ts:30-37` · function · ×1 files · ×1 uses

```ts
export function useFrontContent(kinds: readonly string[]): OpenView | null
```

Of several `kinds` one overview opens: the view on screen that came to the front last, null without one.

**`useIsInSidebar`** · `src/frontend/components/ui/snap-view/sidebarTools.ts:28-30` · function · ×1 files · ×1 uses

```ts
export function useIsInSidebar(id: string): boolean
```

Whether the view `id` lies in the left sidebar, where it is slim.

**`useMenuPopover`** · `src/frontend/components/ui/MenuPopover.tsx:35-46` · function · ×1 files · ×1 uses

```tsx
export function useMenuPopover({ escape = true }: { escape?: boolean } = {}): MenuPopoverState
```

Open state of a trigger plus popover menu, closed by a mousedown outside `ref` and, with `escape`, by Escape.

**`useOffersSidebar`** · `src/frontend/components/ui/SidebarTakeover.tsx:49-54` · function · ×1 files · ×1 uses

```tsx
export function useOffersSidebar()
```

Says that the app's sidebar is there to be claimed, for the component that draws it.

**`useOpenItem`** · `src/frontend/components/ui/snap-view/SnapContent.tsx:158-160` · function · ×1 files · ×1 uses

```tsx
export function useOpenItem(): (item: WorkspaceItem) => void
```

Shows an item in the tabs, for a view's content, which lies outside of them.

**`useReportCovered`** · `src/frontend/components/ui/snap-view/content.ts:40-46` · function · ×1 files · ×1 uses

```ts
export function useReportCovered(id: string, isCovered: boolean)
```

The side panel tells whether it covers the view `id` docked in it.

**`useSidebarTakeover`** · `src/frontend/components/ui/SidebarTakeover.tsx:73-100` · function · ×1 files · ×1 uses

```tsx
export function useSidebarTakeover(view: RefObject<HTMLElement | null>, isInFront: boolean, onClose?: () => void): SidebarClaim | null
```

The sidebar claimed while `view` is on screen and `isInFront`, null where the app has none. With `onClose` (keep it stable) shutting the sidebar on the view's content closes the view instead of only hiding the content.

**`useSidebarView`** · `src/frontend/components/ui/snap-view/SidebarView.tsx:18-20` · function · ×1 files · ×1 uses

```tsx
export function useSidebarView(): OpenView | null
```

The view docked in the left sidebar, null without one.

**`useUnchangedItems`** · `src/frontend/components/diagram/useUnchangedItems.ts:48-51` · function · ×1 files · ×2 uses

```ts
export function useUnchangedItems<T extends Item>(items: T[]): T[]
```

The given items, as the objects of the render before where their content is the same; the list itself too.

**`viewTabItem`** · `src/frontend/components/ui/snap-view/defineSnapView.ts:43-47` · function · ×1 files · ×1 uses

```ts
export function viewTabItem(definition: SnapViewKind, params: SnapParams): WorkspaceItem | null
```

What a tab shows for the view, null for one only its own tab renders.

**`watchOpenViews`** · `src/frontend/components/ui/snap-view/openViews.ts:237-255` · function · ×1 files · ×1 uses

```ts
export function watchOpenViews({ projectOf, showsFile }: { projectOf: (path: string, current: string | null) => string | null; showsFile: (view: OpenView) => boolean }): () => void
```

Bring back the views open before a reload and follow renamed and deleted files until the returned function runs.

- `projectOf` names the project of a file after its move
- `showsFile` tells whether a view's path is a file's, unlike e.g. a plugin's name

**`wholeWords`** · `src/frontend/components/content/passages/shownText.ts:62-69` · function · ×1 files · ×1 uses

```ts
export function wholeWords(range: Range): Range
```

`range` with the words it begins and ends in taken whole.
