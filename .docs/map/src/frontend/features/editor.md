# `src/frontend/features/editor`

Shared views and editors for files and documents in the desktop app: text, canvas, architecture, PDF, diffs, terminals.

Tabs, chats and workbenches open files, the factory screens show a task's changes, and this directory gives them shared views and editors for it. A path is either absolute, meaning a file on the host's disk, or the key of a document stored by the app; that difference decides how its text is saved and followed for changes, and which editor a canvas opens in. Text documents are edited in Neovim, which runs on the backend and is shown through a browser terminal, when the user turned it on (it is off by default) and the backend offers it to the login. Otherwise documents open in a plain browser code editor, and the side panel shows text read-only.

`DocumentEditor.tsx` picks the view for a document by its path, while a file link in an agent thread goes to `FilePanel.tsx`, the panel beside a tab's chat, which renders it through `RootFileView.tsx`; in read-only session transcripts file links open nothing. `snapViews.tsx` defines the views that float over the app or dock in that panel. With Neovim, `NeovimEditor.tsx` joins the socket session of `neovimSession.ts`, which holds back commands sent before it is open, to the terminal of `neovimDisplay.ts`; the running Neovim holds the unsaved text. `useWorkbenchEditor.ts` keeps several files as buffers of one session and hands changes made on disk to the backend, which merges them into unsaved edits. Terminals live outside React, so hiding or moving a view does not end the session, but closing the document discards unsaved edits; code that takes a document out of its tab or window saves them first through `openDocuments.ts`. In the plain text editor, a save names the text the edit was made from, so the backend merges in changes made elsewhere since; when both changed the same lines it is refused with a message, and a further save replaces the stored text. A text document that fails to load shows an error, and its stored content stays untouched; one that does not exist opens blank in the document editor.

## Boundaries

- Start page code loads the heavy editors only through dynamic imports, most of them in the `Lazy*` modules, some in the file that shows them, such as `FilePanel.tsx`: a static import puts them in the start page's bundle
- Neovim messages must match the backend route `src/backend/routes/neovim.py` on both sides
- PDFs, notebooks on disk, and Markdown and LaTeX files a tab opens in the workbench do not pass through `DocumentEditor.tsx`: the tab gives them surfaces of their own

## Where to change

- Support a new file type when opening a document or a file link: `src/frontend/features/editor/DocumentEditor.tsx`, `src/frontend/features/editor/RootFileView.tsx`
- Add a message or command between the app and a running Neovim session: `src/frontend/features/editor/neovimProtocol.ts`, `src/frontend/features/editor/neovimSession.ts`
- Change how files are switched, renamed or kept in step with disk changes in one Neovim session: `src/frontend/features/editor/useWorkbenchEditor.ts`
- Change the AI edits of a selection or of the whole text: `src/frontend/features/editor/AssistedConsoleEditor.tsx`, `src/frontend/features/editor/EditorSidebar.tsx`
- Change terminal looks or resizing for both Neovim and the shell: `src/frontend/features/editor/terminalSlot.ts`, `src/frontend/features/editor/terminalTheme.ts`
- Make a tool's documents open rendered instead of as text: `src/frontend/features/editor/useEditorView.ts`

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                               | Description |
| ------------------------------------------------------------------ | --- |
| [`architecture/`](editor/architecture.md)                          | The architecture editor: draw, connect and edit a project's software architecture as a diagram or as text. |
| [`canvas/`](editor/canvas.md)                                      | The infinite drawing canvas: handwriting, text notes, pages, images and live document windows, edited together live. |
| [`diff/`](editor/diff.md)                                          | Code review views: show changed files as a diff, take comments on lines and send them as one review. |
| [`pdf/`](editor/pdf.md)                                            | Working with PDFs: drawing and highlighting on the pages, and an AI assistant that answers questions about them. |
| [`AssistedConsoleEditor.tsx`](editor/AssistedConsoleEditor.tsx.md) | Plain code editor with inline AI edits: Ctrl+I on a selection opens an edit panel between the lines. |
| [`ConsoleEditor.tsx`](editor/ConsoleEditor.tsx.md)                 | Bare browser code editor: a text field over a syntax-highlighted backdrop, with line numbers. |
| [`DockedViews.tsx`](editor/DockedViews.tsx.md)                     | The snap views docked in the enclosing tab, each a tab of its side panel. |
| [`DocumentEditor.tsx`](editor/DocumentEditor.tsx.md)               | Picks the right viewer or editor for a document by its path: image, architecture source, canvas or text. |
| [`DocumentPicker.tsx`](editor/DocumentPicker.tsx.md)               | Search window to attach a document, listing the current project's documents or those of all projects. |
| [`EditorShell.tsx`](editor/EditorShell.tsx.md)                     | Frame of a document editor: an overlay that fills the pane, with a paper or transparent background. |
| [`EditorSidebar.tsx`](editor/EditorSidebar.tsx.md)                 | AI help while editing: a chat sidebar that rewrites the whole document and a panel that rewrites a selection. |
| [`EditorViewSwitch.tsx`](editor/EditorViewSwitch.tsx.md)           | The two switches between a document's text and its rendered view, for ordinary notes and for tool artifacts. |
| [`FilePanel.tsx`](editor/FilePanel.tsx.md)                         | The right side panel of a tab, beside the chat: shows opened files, pinned tabs and other side content. |
| [`FileViewer.tsx`](editor/FileViewer.tsx.md)                       | File finder window: fuzzy search, folder browsing and a preview of the highlighted file. |
| [`InsertVisual.tsx`](editor/InsertVisual.tsx.md)                   | The picker that puts a saved visual (`VisualActions.tsx`) into the text being edited: a plot as a still image, a… |
| [`LazyDocumentEditor.ts`](editor/LazyDocumentEditor.ts.md)         | Loads the document editor on demand, so its viewers and editors stay out of the start page's bundle. |
| [`LazyOCRPanel.ts`](editor/LazyOCRPanel.ts.md)                     | Loads the OCR panel on demand, since it opens only after an OCR drawing. |
| [`NeovimEditor.tsx`](editor/NeovimEditor.tsx.md)                   | Runs Neovim in the browser: a terminal connected to a Neovim process on the backend, plus its view. |
| [`OCRPanel.tsx`](editor/OCRPanel.tsx.md)                           | Full-pane panel that turns an image into LaTeX: streamed text to edit, rendered preview and an AI edit chat. |
| [`RawFileView.tsx`](editor/RawFileView.tsx.md)                     | Read-only view of an image or PDF file on disk that refreshes when the file changes. |
| [`RootFileView.tsx`](editor/RootFileView.tsx.md)                   | Shows a file from disk in the tab's side panel by its type, and offers a read-only preview of any file. |
| [`ShellTerminal.tsx`](editor/ShellTerminal.tsx.md)                 | Floating terminal windows, one per tab, running a login shell on the backend host. |
| [`TextDocumentEditor.tsx`](editor/TextDocumentEditor.tsx.md)       | Editor for text documents with edit and rendered preview, in Neovim or in the browser's code editor. |
| [`clipboardPaste.ts`](editor/clipboardPaste.ts.md)                 | Pastes from the clipboard into LaTeX and Markdown files, storing screenshots as image files near them. |
| [`neovimProtocol.ts`](editor/neovimProtocol.ts.md)                 | Defines the JSON messages between the browser and a Neovim session on the backend. |
| [`openDocuments.ts`](editor/openDocuments.ts.md)                   | Saving the unsaved text of an open document editor before the document moves to another place, where a new editor reads… |
| [`snapViews.tsx`](editor/snapViews.tsx.md)                         | The editor's views that float and snap (`components/ui/snap-view`): drawings, C4 diagrams, documents and files on disk. |
| [`terminalSlot.ts`](editor/terminalSlot.ts.md)                     | Places a running terminal in the page: attaches, focuses, resizes and recolours it, shared by Neovim and shell. |
| [`terminalTheme.ts`](editor/terminalTheme.ts.md)                   | Derives terminal colours and fonts from the app theme, for the Neovim and shell terminals. |
| [`useEditorView.ts`](editor/useEditorView.ts.md)                   | Decides whether a text document opens as source or rendered, and follows file links in a rendered preview. |
| [`useOcrStream.ts`](editor/useOcrStream.ts.md)                     | Streams the LaTeX a model reads from an image into editable text. |
| [`usePreviewEdits.ts`](editor/usePreviewEdits.ts.md)               | Stores edits made in the rendered Markdown preview beside Neovim, and says what the preview shows meanwhile. |
| [`useWorkbenchEditor.ts`](editor/useWorkbenchEditor.ts.md)         | Edits several files in one Neovim session, keeping its buffers in step with the disk, renames and the shown file. |

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/content/passages/`](../components/content/passages.md)
- [`src/frontend/components/content/pdf/`](../components/content/pdf.md)
- [`src/frontend/components/diagram/`](../components/diagram.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/components/ui/file-tree/`](../components/ui/file-tree.md)
- [`src/frontend/components/ui/snap-view/`](../components/ui/snap-view.md)
- [`src/frontend/components/ui/top-bar/`](../components/ui/top-bar.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/notebook/`](notebook.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
- [`src/frontend/lib/perf/`](../lib/perf.md)
- [`src/frontend/lib/platform/`](../lib/platform.md)
- [`src/frontend/lib/settings/`](../lib/settings.md)
- [`src/frontend/packages/chat-ui/src/`](../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/app/share/`](../app/share.md)
- [`src/frontend/features/conversation/composer/`](conversation/composer.md)
- [`src/frontend/features/conversation/preview/`](conversation/preview.md)
- [`src/frontend/features/factory/`](factory.md)
- [`src/frontend/features/mobile/files/`](mobile/files.md)
- [`src/frontend/features/mobile/review/`](mobile/review.md)
- [`src/frontend/features/mobile/thread/`](mobile/thread.md)
- [`src/frontend/features/pi/`](pi.md)
- [`src/frontend/features/workbench/`](workbench.md)
- [`src/frontend/features/zettelkasten/`](zettelkasten.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useFreePanelFront`](editor/FilePanel.tsx.md#interface-useFreePanelFront) | function | ×6 | ×7 | Expand the panel and take the front from its pinned tab, for a click that opens something there: a `bare` `FilePanel`,… | `src/frontend/features/editor/FilePanel.tsx:153-155` |
| [`FilePanel`](editor/FilePanel.tsx.md#interface-FilePanel) | function | ×5 | ×10 | Show `children` in the tab's file panel. The header holds the collapse toggle in the panel's top-left corner, then… | `src/frontend/features/editor/FilePanel.tsx:529-560` |
| [`PinnedPanel`](editor/FilePanel.tsx.md#interface-PinnedPanel) | function | ×5 | ×12 | Keep `children` in the tab's file panel as pinned tab `id`, before whatever `FilePanel` shows. Alone it shows in the… | `src/frontend/features/editor/FilePanel.tsx:572-611` |
| [`useOpenFile`](editor/FilePanel.tsx.md#interface-useOpenFile) | function | ×4 | ×4 | Open an absolute file path in this tab's file panel, at 1-based `line` when given (in Neovim). | `src/frontend/features/editor/FilePanel.tsx:138-140` |
| [`BranchDiffFile`](editor/diff/branchPatch.ts.md#interface-BranchDiffFile) | interface | ×3 | ×5 | One file of a branch's diff, shaped like a changed file of a root diff. | `src/frontend/features/editor/diff/branchPatch.ts:9-20` |
| [`NeovimEditor`](editor/NeovimEditor.tsx.md#interface-NeovimEditor) | function | ×3 | ×3 | Show `terminal` here. Keys stop at this element, so app shortcuts never steal them. | `src/frontend/features/editor/NeovimEditor.tsx:358-371` |
| [`useBranchDiff`](editor/diff/useBranchDiff.ts.md#interface-useBranchDiff) | function | ×3 | ×3 | The files of the diff `read` answers, undefined until the first answer. | `src/frontend/features/editor/diff/useBranchDiff.ts:22-56` |
| [`useBranchReview`](editor/diff/useBranchDiff.ts.md#interface-useBranchReview) | function | ×3 | ×3 | The review of `files` as the diff views take it: comments kept under `key`, sent to `target`. | `src/frontend/features/editor/diff/useBranchDiff.ts:59-64` |
| [`usePanelView`](editor/FilePanel.tsx.md#interface-usePanelView) | function | ×3 | ×3 | Pinned tab `id` as a view to open and leave again: `show` mounts its `PinnedPanel`, `unmount` takes it away. Without… | `src/frontend/features/editor/FilePanel.tsx:169-181` |
| [`InsertVisual`](editor/InsertVisual.tsx.md#interface-InsertVisual) | function | ×2 | ×2 |  | `src/frontend/features/editor/InsertVisual.tsx:37-84` |
| [`NeovimCommand`](editor/neovimProtocol.ts.md#interface-NeovimCommand) | type | ×2 | ×2 | What the app asks of a running session. | `src/frontend/features/editor/neovimProtocol.ts:4-24` |
| [`PanelLauncher`](editor/FilePanel.tsx.md#interface-PanelLauncher) | function | ×2 | ×2 | Keep the tab of pinned panel `id` in the row while mounted. `onOpen` runs on every click, also while the panel is open;… | `src/frontend/features/editor/FilePanel.tsx:614-620` |
| [`canvasView`](editor/snapViews.tsx.md#interface-canvasView) | constant | ×2 | ×3 |  | `src/frontend/features/editor/snapViews.tsx:31-38` |
| [`loadDiagram`](editor/InsertVisual.tsx.md#interface-loadDiagram) | function | ×2 | ×2 | The Markdown of the saved diagram at `path`. | `src/frontend/features/editor/InsertVisual.tsx:33-35` |
| [`saveOpenDocument`](editor/openDocuments.ts.md#interface-saveOpenDocument) | function | ×2 | ×2 | Save what the open editors of `path` hold unsaved. False when one could not: the document then has to stay where it is. | `src/frontend/features/editor/openDocuments.ts:22-25` |
| [`useNeovimTerminal`](editor/NeovimEditor.tsx.md#interface-useNeovimTerminal) | function | ×2 | ×2 | Run one backend Neovim session for `document`, which is its first buffer. | `src/frontend/features/editor/NeovimEditor.tsx:103-349` |
| [`usePanelTabShown`](editor/FilePanel.tsx.md#interface-usePanelTabShown) | function | ×2 | ×2 | Whether pinned tab `id` is the shown one and the panel is not collapsed. A hidden tab stays mounted, so its content… | `src/frontend/features/editor/FilePanel.tsx:184-187` |
| [`ARTIFACT_FILL`](editor/useEditorView.ts.md#interface-ARTIFACT_FILL) | constant | ×1 | ×1 | Classes that give a diagram its container's whole height (`PictureFrame`) instead of its size in a chat, below the… | `src/frontend/features/editor/useEditorView.ts:19` |
| [`BranchDiff`](editor/diff/BranchDiff.tsx.md#interface-BranchDiff) | function | ×1 | ×1 | A branch's changes. `files` come parsed by `parseBranchDiff` (undefined while the first read runs), `root` names the… | `src/frontend/features/editor/diff/BranchDiff.tsx:14-21` |
| [`CanvasCaptureContext`](editor/canvas/LazyCanvas.ts.md#interface-CanvasCaptureContext) | constant | ×1 | ×2 | Receives every canvas screenshot as a PNG, beside the clipboard copy, e.g. to attach it to the canvas's chat. Here, not… | `src/frontend/features/editor/canvas/LazyCanvas.ts:7` |
| [`ConsoleEditor`](editor/ConsoleEditor.tsx.md#interface-ConsoleEditor) | function | ×1 | ×1 | Code editor made of a transparent textarea over a Shiki-highlighted backdrop with line numbers. | `src/frontend/features/editor/ConsoleEditor.tsx:42-138` |
| [`DockedViews`](editor/DockedViews.tsx.md#interface-DockedViews) | function | ×1 | ×1 |  | `src/frontend/features/editor/DockedViews.tsx:32-40` |
| [`DocumentPicker`](editor/DocumentPicker.tsx.md#interface-DocumentPicker) | function | ×1 | ×1 | Searchable document list scoped to the project or all documents. Left arrow toggles scope. | `src/frontend/features/editor/DocumentPicker.tsx:23-73` |
| [`Draft`](editor/diff/useReviewSession.ts.md#interface-Draft) | type | ×1 | ×1 | New note when noteId is null, otherwise an existing note. | `src/frontend/features/editor/diff/useReviewSession.ts:17` |
| [`FilePanelProvider`](editor/FilePanel.tsx.md#interface-FilePanelProvider) | function | ×1 | ×2 | Own one tab's right file panel, which shares the width with the chat. | `src/frontend/features/editor/FilePanel.tsx:209-382` |
| [`FilePanelSlot`](editor/FilePanel.tsx.md#interface-FilePanelSlot) | function | ×1 | ×1 | The panel itself, placed right after the tab's main surface: the right `SidePanel`. | `src/frontend/features/editor/FilePanel.tsx:392-437` |
| [`FilePanelToggle`](editor/FilePanel.tsx.md#interface-FilePanelToggle) | function | ×1 | ×1 | Top bar toggle opening the collapsed or empty file panel. Expanded, the panel's own corner holds the toggle. | `src/frontend/features/editor/FilePanel.tsx:440-444` |
| [`FileViewer`](editor/FileViewer.tsx.md#interface-FileViewer) | function | ×1 | ×1 | File picker with fuzzy search, directory drill-down (ArrowRight in, ArrowLeft up) and the highlighted file previewed in… | `src/frontend/features/editor/FileViewer.tsx:105-196` |
| [`LOAD_MESSAGES`](editor/FilePanel.tsx.md#interface-LOAD_MESSAGES) | constant | ×1 | ×2 |  | `src/frontend/features/editor/FilePanel.tsx:622-627` |
| [`LazyAnnotatedPdfViewer`](editor/pdf/LazyAnnotatedPdfViewer.ts.md#interface-LazyAnnotatedPdfViewer) | constant | ×1 | ×1 | Own module, like LazyPdfViewer: a static import would pull react-pdf and pdf.js into every importer's bundle. | `src/frontend/features/editor/pdf/LazyAnnotatedPdfViewer.ts:6-9` |
| [`LazyArchitectureWindow`](editor/architecture/LazyArchitectureWindow.ts.md#interface-LazyArchitectureWindow) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would pull React Flow, libavoid and the diagram surface into… | `src/frontend/features/editor/architecture/LazyArchitectureWindow.ts:6-9` |
| [`LazyBranchDiff`](editor/diff/LazyDiffViewer.ts.md#interface-LazyBranchDiff) | constant | ×1 | ×1 |  | `src/frontend/features/editor/diff/LazyDiffViewer.ts:12-15` |
| [`LazyDiffViewer`](editor/diff/LazyDiffViewer.ts.md#interface-LazyDiffViewer) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would put the diff and review surfaces in the start page's… | `src/frontend/features/editor/diff/LazyDiffViewer.ts:7-10` |
| [`LazyDocumentEditor`](editor/LazyDocumentEditor.ts.md#interface-LazyDocumentEditor) | constant | ×1 | ×2 | Own module, like LazyAnnotatedPdfViewer: a static import would put every document viewer and editor in the start page's… | `src/frontend/features/editor/LazyDocumentEditor.ts:6-9` |
| [`LazyOCRPanel`](editor/LazyOCRPanel.ts.md#interface-LazyOCRPanel) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: the OCR panel opens only after an OCR drawing, a static import would put it in… | `src/frontend/features/editor/LazyOCRPanel.ts:6-9` |
| [`LazyPdfAssistant`](editor/pdf/LazyPdfAssistant.ts.md#interface-LazyPdfAssistant) | constant | ×1 | ×2 | Own module, like LazyAnnotatedPdfViewer: a static import would put the PDF assistant and its chat in the start page's… | `src/frontend/features/editor/pdf/LazyPdfAssistant.ts:6-9` |
| [`LazySharedCanvas`](editor/canvas/LazyCanvas.ts.md#interface-LazySharedCanvas) | constant | ×1 | ×1 |  | `src/frontend/features/editor/canvas/LazyCanvas.ts:25-28` |
| [`NO_NOTES`](editor/diff/useReviewSession.ts.md#interface-NO_NOTES) | constant | ×1 | ×1 |  | `src/frontend/features/editor/diff/useReviewSession.ts:26` |
| [`NeovimSelection`](editor/NeovimEditor.tsx.md#interface-NeovimSelection) | type | ×1 | ×1 | Lines picked in visual mode with the ask keymap, 1-based and inclusive, `text` is those full lines of the file at… | `src/frontend/features/editor/NeovimEditor.tsx:50` |
| [`NeovimStopped`](editor/NeovimEditor.tsx.md#interface-NeovimStopped) | function | ×1 | ×1 | Neovim's stopped page: an optional `message` over one button, filling its positioned parent. | `src/frontend/features/editor/NeovimEditor.tsx:374-383` |
| [`ReviewActions`](editor/diff/useReviewSession.ts.md#interface-ReviewActions) | type | ×1 | ×4 |  | `src/frontend/features/editor/diff/useReviewSession.ts:19-24` |
| [`ReviewNote`](editor/diff/review.ts.md#interface-ReviewNote) | interface | ×1 | ×4 |  | `src/frontend/features/editor/diff/review.ts:24-27` |
| [`ShellTerminals`](editor/ShellTerminal.tsx.md#interface-ShellTerminals) | function | ×1 | ×1 | Floating login shells on the backend host, one per tab, for logins with host access on a platform that hosts a terminal. | `src/frontend/features/editor/ShellTerminal.tsx:206-248` |
| [`WorkbenchEditor`](editor/useWorkbenchEditor.ts.md#interface-WorkbenchEditor) | interface | ×1 | ×2 |  | `src/frontend/features/editor/useWorkbenchEditor.ts:35-63` |
| [`anchorAt`](editor/diff/review.ts.md#interface-anchorAt) | function | ×1 | ×1 | Anchor at `lines[index]`, quoting neighbours within the same hunk. | `src/frontend/features/editor/diff/review.ts:34-45` |
| [`diagramView`](editor/snapViews.tsx.md#interface-diagramView) | constant | ×1 | ×1 |  | `src/frontend/features/editor/snapViews.tsx:50-57` |
| [`documentView`](editor/snapViews.tsx.md#interface-documentView) | constant | ×1 | ×1 | A document as its tab shows it: Markdown and text to edit, PDFs with their ink, images. | `src/frontend/features/editor/snapViews.tsx:62-73` |
| [`fileView`](editor/snapViews.tsx.md#interface-fileView) | constant | ×1 | ×1 | A file on disk to look at, never to edit: images, plots, PDFs, rendered Markdown. | `src/frontend/features/editor/snapViews.tsx:76-82` |
| [`followFileLink`](editor/useEditorView.ts.md#interface-followFileLink) | function | ×1 | ×1 | A click on a rendered `#file:&lt;path>` link hands `&lt;path>` to `onNavigate` instead of changing the URL hash. | `src/frontend/features/editor/useEditorView.ts:22-27` |
| [`isToolArtifact`](editor/useEditorView.ts.md#interface-isToolArtifact) | function | ×1 | ×1 | Plots, mind maps and diagrams open rendered, their text is the secondary view. | `src/frontend/features/editor/useEditorView.ts:13-16` |
| [`locateNote`](editor/diff/review.ts.md#interface-locateNote) | function | ×1 | ×1 | Resolve by line text and adjacent same-side context, leaving ambiguous matches outdated. | `src/frontend/features/editor/diff/review.ts:48-82` |
| [`openAgentTerminal`](editor/ShellTerminal.tsx.md#interface-openAgentTerminal) | function | ×1 | ×1 | Open the active tab's terminal on the running processes of agent thread `threadId`. | `src/frontend/features/editor/ShellTerminal.tsx:23-25` |
| [`storeDiagramImage`](editor/clipboardPaste.ts.md#interface-storeDiagramImage) | function | ×1 | ×1 | Store the diagram *fence* as a PDF next to the LaTeX file at *path*, like `storePlotImage`, named after *name*. | `src/frontend/features/editor/clipboardPaste.ts:28-30` |
| [`storeOldScratch`](editor/canvas/oldScratch.ts.md#interface-storeOldScratch) | function | ×1 | ×1 | Store the old scratch canvas as `Scratch &lt;date>` under the general canvases. | `src/frontend/features/editor/canvas/oldScratch.ts:20-29` |
| [`storePlotImage`](editor/clipboardPaste.ts.md#interface-storePlotImage) | function | ×1 | ×1 | Store the saved plot *plot* as a still image next to the document at *path*, like `storeClipboardImage`. | `src/frontend/features/editor/clipboardPaste.ts:23-25` |
| [`useDocumentTitle`](editor/snapViews.tsx.md#interface-useDocumentTitle) | function | ×1 | ×1 | Name of a document as the sidebar shows it. | `src/frontend/features/editor/snapViews.tsx:22-25` |
| [`usePreviewEdits`](editor/usePreviewEdits.ts.md#interface-usePreviewEdits) | function | ×1 | ×1 | The text a preview shows and its `edit` handler. Pass stable callbacks: `edit` changes with them, and the preview… | `src/frontend/features/editor/usePreviewEdits.ts:46-105` |
| [`useRevealPanelTab`](editor/FilePanel.tsx.md#interface-useRevealPanelTab) | function | ×1 | ×1 | Show a pinned tab of this tab's file panel by its id, expanding the panel; one not pinned yet shows once it is. A held… | `src/frontend/features/editor/FilePanel.tsx:148-150` |
| [`useReviewSession`](editor/diff/useReviewSession.ts.md#interface-useReviewSession) | function | ×1 | ×1 | Persisted notes of `root`, the open draft, and delivery to `review` or the clipboard. | `src/frontend/features/editor/diff/useReviewSession.ts:29-81` |
| [`useWorkbenchEditor`](editor/useWorkbenchEditor.ts.md#interface-useWorkbenchEditor) | function | ×1 | ×1 | One Neovim session over the files of a workbench: the shown file and every other file shown since, as hidden buffers. | `src/frontend/features/editor/useWorkbenchEditor.ts:81-275` |

**`useFreePanelFront`** · `src/frontend/features/editor/FilePanel.tsx:153-155` · function · ×6 files · ×7 uses

```tsx
export function useFreePanelFront(): () => void
```

Expand the panel and take the front from its pinned tab, for a click that opens something there: a `bare` `FilePanel`, a `PinnedPanel` or `useRevealPanelTab`. What opens by itself must not call it.

**`FilePanel`** · `src/frontend/features/editor/FilePanel.tsx:529-560` · function · ×5 files · ×10 uses

```tsx
export function FilePanel({ label, onClose, actions, width, bare = false, children }: {
  label: string
  onClose: () => void
  actions?: ReactNode
  width?: number
  bare?: boolean
  children: ReactNode
})
```

Show `children` in the tab's file panel. The header holds the collapse toggle in the panel's top-left corner, then `label`, `actions` and a close button.

- `width` px replaces the half-share open width
- `bare` keeps only the toggle and `actions`, the toggle then closes through `onClose`, for owners with their own reopen control (PDF chat, workbench chat). It may open by itself, so a held tab stays in front: a click that opens it calls `useFreePanelFront`
- Beside pinned tabs a `bare` one gets the tab row too, with its `actions` in a row below while it shows

**`PinnedPanel`** · `src/frontend/features/editor/FilePanel.tsx:572-611` · function · ×5 files · ×12 uses

```tsx
export function PinnedPanel({ id, label, icon, order, isActive = false, onClose, isHeld = false, detach, revealKey = null, children }: {
  id: string
  label: string
  icon: LucideIcon
  order: number
  isActive?: boolean
  onClose?: () => void
  isHeld?: boolean
  detach?: TabDetach
  revealKey?: string | null
  children: ReactNode
})
```

Keep `children` in the tab's file panel as pinned tab `id`, before whatever `FilePanel` shows. Alone it shows in the same card with only its tab.

- Pinned tabs sort by `order`; with `onClose` the tab has a close button
- Opening a file switches to the file's tab, the pinned tabs stay one click away
- A new non-null `revealKey` (the newest `/btw` question) shows this tab and expands the panel
- `isHeld` keeps it in front of what opens by itself, once revealed, picked or pressed. The others also mount again with an old `revealKey`, so a click outside the panel that opens one calls `useFreePanelFront`
- Unmounted while in front it puts back what it covered
- `detach` lets the user take the content out, by the header's button or by dragging the tab

**`useOpenFile`** · `src/frontend/features/editor/FilePanel.tsx:138-140` · function · ×4 files · ×4 uses

```tsx
export function useOpenFile(): (path: string, line?: number) => void
```

Open an absolute file path in this tab's file panel, at 1-based `line` when given (in Neovim).

**`BranchDiffFile`** · `src/frontend/features/editor/diff/branchPatch.ts:9-20` · interface · ×3 files · ×5 uses

```ts
export interface BranchDiffFile
```

One file of a branch's diff, shaped like a changed file of a root diff.

**`NeovimEditor`** · `src/frontend/features/editor/NeovimEditor.tsx:358-371` · function · ×3 files · ×3 uses

```tsx
export function NeovimEditor({ terminal, status, onRestart, className }: {
  terminal: NeovimTerminal | null
  status: NeovimStatus
  onRestart: () => void
  className?: string
})
```

Show `terminal` here. Keys stop at this element, so app shortcuts never steal them.

**`useBranchDiff`** · `src/frontend/features/editor/diff/useBranchDiff.ts:22-56` · function · ×3 files · ×3 uses

```ts
export function useBranchDiff(read: () => Promise<BranchChanges>, revision: string | number, isEnabled: boolean): { files: BranchDiffFile[] | undefined; error: string }
```

The files of the diff `read` answers, undefined until the first answer.

- Read only while `isEnabled`: when first enabled and whenever `revision` differs from the one read last
- The files read last stay held while disabled and until the new ones arrive
- `read` has to keep its identity: a new one is another diff, read at once, and the files of the former one are dropped

**`useBranchReview`** · `src/frontend/features/editor/diff/useBranchDiff.ts:59-64` · function · ×3 files · ×3 uses

```ts
export function useBranchReview(key: string, files: BranchDiffFile[] | undefined, target: ReviewTarget)
```

The review of `files` as the diff views take it: comments kept under `key`, sent to `target`.

**`usePanelView`** · `src/frontend/features/editor/FilePanel.tsx:169-181` · function · ×3 files · ×3 uses

```tsx
export function usePanelView(id: string, show: () => void, unmount?: () => void): PanelView
```

Pinned tab `id` as a view to open and leave again: `show` mounts its `PinnedPanel`, `unmount` takes it away. Without `unmount` closing only hides the tab, for one whose content goes on.

**`InsertVisual`** · `src/frontend/features/editor/InsertVisual.tsx:37-84` · function · ×2 files · ×2 uses

```tsx
export function InsertVisual({ projectSlug, onPlot, onDiagram, onError }: InsertVisualProps)
```

**`NeovimCommand`** · `src/frontend/features/editor/neovimProtocol.ts:4-24` · type · ×2 files · ×2 uses

```ts
export type NeovimCommand
```

What the app asks of a running session.

**`PanelLauncher`** · `src/frontend/features/editor/FilePanel.tsx:614-620` · function · ×2 files · ×2 uses

```tsx
export function PanelLauncher({ id, label, icon, order, onOpen }: Launcher)
```

Keep the tab of pinned panel `id` in the row while mounted. `onOpen` runs on every click, also while the panel is open; an open one is shown by the row itself.

**`canvasView`** · `src/frontend/features/editor/snapViews.tsx:31-38` · constant · ×2 files · ×3 uses

```tsx
export const canvasView
```

**`loadDiagram`** · `src/frontend/features/editor/InsertVisual.tsx:33-35` · function · ×2 files · ×2 uses

```tsx
export async function loadDiagram(path: string): Promise<string>
```

The Markdown of the saved diagram at `path`.

**`saveOpenDocument`** · `src/frontend/features/editor/openDocuments.ts:22-25` · function · ×2 files · ×2 uses

```ts
export async function saveOpenDocument(path: string): Promise<boolean>
```

Save what the open editors of `path` hold unsaved. False when one could not: the document then has to stay where it is.

**`useNeovimTerminal`** · `src/frontend/features/editor/NeovimEditor.tsx:103-349` · function · ×2 files · ×2 uses

```tsx
export function useNeovimTerminal(document: NeovimDocument | null, save: (text: string, path: string, base: string) => Promise<string>, onQuit: (restart: () => void) => void, options: NeovimOptions = {})
```

Run one backend Neovim session for `document`, which is its first buffer.

- `:w` of any buffer calls `save(text, path, base)`, whose resolved text replaces that buffer if it differs. `base` is the stored text `text` was made from, to save over
- Yanks (`y`) and deletes (`x`, `d`, `c`) are copied to the browser clipboard
- Esc in normal mode gives focus back to the app (`leave`): the closest focusable element around the terminal, else the page
- `:q` with exit code 0 calls `onQuit`, whose `restart` starts a fresh session for an owner that stays mounted
- `send(command)` sends a `NeovimCommand`, true when the session took it, false without a session
  - `open_file` shows the buffer of another file, loading it from disk when it is not open yet. With `line` the cursor goes to that 1-based line and 0-based UTF-8 byte `column` (0 without one), also when the file is already shown. The buffer shown before
    stays loaded with its unsaved edits, nothing is saved. Sent while the session connects it waits for the socket
  - `set_content` hands text that is already on disk to the buffer of `path`, hidden or shown. While the session is opening the latest text per path waits for the open frame
    - An unmodified buffer is replaced (one undo step) and stays unmodified
    - A modified buffer gets the text merged into its unsaved edits, the agent's lines win where both changed, and stays modified
  - `edit_content` puts an edit made from a text with unsaved edits into the buffer, unsaved like them. False while the session is not open
  - `renamed` renames the buffer of `from` (kept while connecting too), keeping its text and unsaved edits. A changed `document.path` under the same `key` renames the buffer of the previous path
  - `insert_lines` inserts lines below the cursor of the shown buffer, `insert_frame` a Beamer frame after the frame under the cursor (at the cursor outside one), cursor on its title. Both false while the session is not open
- Neovim's `p` and `"+p` ask the browser clipboard (`clipboard_read`). A screenshot is stored in the image folder next to the shown LaTeX or Markdown file and pasted as its reference, text as text, a failure is shown in Neovim. Ctrl+Shift+V of a screenshot is stored the same way and sent as `insert_image` with its placeholder path, filling an `example-image` placeholder on the cursor line
- Unmounting or a new `document.key` discards unsaved edits
- A `notebook` document's buffer is virtual (never read from or written to disk), `:w` still calls `save`. Shift+Enter and Ctrl+Enter are sent as `<S-CR>` and `<C-CR>`, the cell they ran arrives as `run_cell`
- `unsaved` holds the text of each Markdown buffer that has unsaved edits, by path, following the typing. Empty without a session
- `saveUnsaved(path)` saves that buffer like `:w`. It rejects with the reason when the text was not stored, without a session there is nothing to save
- App events (`NeovimEvent`) go to their handler in `options.on`

**`usePanelTabShown`** · `src/frontend/features/editor/FilePanel.tsx:184-187` · function · ×2 files · ×2 uses

```tsx
export function usePanelTabShown(id: string): boolean
```

Whether pinned tab `id` is the shown one and the panel is not collapsed. A hidden tab stays mounted, so its content asks here before it loads.

**`ARTIFACT_FILL`** · `src/frontend/features/editor/useEditorView.ts:19` · constant · ×1 files · ×1 uses

```ts
export const ARTIFACT_FILL
```

Classes that give a diagram its container's whole height (`PictureFrame`) instead of its size in a chat, below the heading a Mermaid document starts with.

**`BranchDiff`** · `src/frontend/features/editor/diff/BranchDiff.tsx:14-21` · function · ×1 files · ×1 uses

```tsx
export function BranchDiff({ files, root, review, renderAsk, onClose, isShown, start }: {
  files: BranchDiffFile[] | undefined; root: string; review: BranchDiffReview; renderAsk?: (props: AskProps) => ReactNode; onClose?: () => void
  /** As in `DiffSurface`. */
  isShown?: boolean
  start?: DiffStartChoice
})
```

A branch's changes. `files` come parsed by `parseBranchDiff` (undefined while the first read runs), `root` names the branch.

**`CanvasCaptureContext`** · `src/frontend/features/editor/canvas/LazyCanvas.ts:7` · constant · ×1 files · ×2 uses

```ts
export const CanvasCaptureContext
```

Receives every canvas screenshot as a PNG, beside the clipboard copy, e.g. to attach it to the canvas's chat. Here, not beside the screenshot code, so its provider stays out of the canvas bundle.

**`ConsoleEditor`** · `src/frontend/features/editor/ConsoleEditor.tsx:42-138` · function · ×1 files · ×1 uses

```tsx
export function ConsoleEditor({
  value,
  onChange,
  language,
  label,
  placeholder = "Waiting for output...",
  readOnly = false,
  startLineNumber = 1,
  fitContent = false,
  onInlineEdit,
}: ConsoleEditorProps)
```

Code editor made of a transparent textarea over a Shiki-highlighted backdrop with line numbers.

**`DockedViews`** · `src/frontend/features/editor/DockedViews.tsx:32-40` · function · ×1 files · ×1 uses

```tsx
export function DockedViews()
```

**`DocumentPicker`** · `src/frontend/features/editor/DocumentPicker.tsx:23-73` · function · ×1 files · ×1 uses

```tsx
export function DocumentPicker({
  projectSlug,
  projectDocuments,
  allDocuments,
  onAttach,
  onAddToProject,
  onClose,
}: DocumentPickerProps)
```

Searchable document list scoped to the project or all documents. Left arrow toggles scope.

**`Draft`** · `src/frontend/features/editor/diff/useReviewSession.ts:17` · type · ×1 files · ×1 uses

```ts
export type Draft
```

New note when noteId is null, otherwise an existing note.

**`FilePanelProvider`** · `src/frontend/features/editor/FilePanel.tsx:209-382` · function · ×1 files · ×2 uses

```tsx
export function FilePanelProvider({ onOpenInWorkbench, children }: { onOpenInWorkbench?: (path: string) => void; children: ReactNode })
```

Own one tab's right file panel, which shares the width with the chat.

- One `FilePanel` shows at a time, opening another closes the shown one
- Each `PinnedPanel` adds a tab before it, the header then switches between them
- `openFile` shows a file root path, e.g. a file link in a Pi answer. With Neovim a text file opened while one is shown becomes another buffer of its session
- Collapsing hides the panel and keeps its content (Neovim keeps running), opening something expands it

**`FilePanelSlot`** · `src/frontend/features/editor/FilePanel.tsx:392-437` · function · ×1 files · ×1 uses

```tsx
export function FilePanelSlot()
```

The panel itself, placed right after the tab's main surface: the right `SidePanel`.

- Opens at the share of the width the two share last dragged on this device (half at first), never wider than the drag limit
- Closed or collapsed it eases shut and stays mounted, so the slot keeps its portal content
- The owner's slot comes before the pinned tabs': while a pinned tab shows, only the owner's header stays in it
- Without an owner the header is the slot's own, so a button in it keeps the focus while the tabs change

**`FilePanelToggle`** · `src/frontend/features/editor/FilePanel.tsx:440-444` · function · ×1 files · ×1 uses

```tsx
export function FilePanelToggle()
```

Top bar toggle opening the collapsed or empty file panel. Expanded, the panel's own corner holds the toggle.

**`FileViewer`** · `src/frontend/features/editor/FileViewer.tsx:105-196` · function · ×1 files · ×1 uses

```tsx
export function FileViewer({
  files,
  onSelect,
  onClose,
  placeholder = "Search files…",
  emptyLabel = "No files",
  statusLabel,
  renderRowSuffix,
  onArrowLeft,
  nameOf = baseName,
  kind = "files",
  isLoading,
}: FileViewerProps)
```

File picker with fuzzy search, directory drill-down (ArrowRight in, ArrowLeft up) and the highlighted file previewed in the picker's window.

**`LOAD_MESSAGES`** · `src/frontend/features/editor/FilePanel.tsx:622-627` · constant · ×1 files · ×2 uses

```tsx
export const LOAD_MESSAGES: Record<FileLoadFailure, string>
```

**`LazyAnnotatedPdfViewer`** · `src/frontend/features/editor/pdf/LazyAnnotatedPdfViewer.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyAnnotatedPdfViewer
```

Own module, like LazyPdfViewer: a static import would pull react-pdf and pdf.js into every importer's bundle.

**`LazyArchitectureWindow`** · `src/frontend/features/editor/architecture/LazyArchitectureWindow.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyArchitectureWindow
```

Own module, like LazyAnnotatedPdfViewer: a static import would pull React Flow, libavoid and the diagram surface into every importer's bundle.

**`LazyBranchDiff`** · `src/frontend/features/editor/diff/LazyDiffViewer.ts:12-15` · constant · ×1 files · ×1 uses

```ts
export const LazyBranchDiff
```

**`LazyDiffViewer`** · `src/frontend/features/editor/diff/LazyDiffViewer.ts:7-10` · constant · ×1 files · ×1 uses

```ts
export const LazyDiffViewer
```

Own module, like LazyAnnotatedPdfViewer: a static import would put the diff and review surfaces in the start page's bundle.

**`LazyDocumentEditor`** · `src/frontend/features/editor/LazyDocumentEditor.ts:6-9` · constant · ×1 files · ×2 uses

```ts
export const LazyDocumentEditor
```

Own module, like LazyAnnotatedPdfViewer: a static import would put every document viewer and editor in the start page's bundle.

**`LazyOCRPanel`** · `src/frontend/features/editor/LazyOCRPanel.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyOCRPanel
```

Own module, like LazyAnnotatedPdfViewer: the OCR panel opens only after an OCR drawing, a static import would put it in the start page's bundle.

**`LazyPdfAssistant`** · `src/frontend/features/editor/pdf/LazyPdfAssistant.ts:6-9` · constant · ×1 files · ×2 uses

```ts
export const LazyPdfAssistant
```

Own module, like LazyAnnotatedPdfViewer: a static import would put the PDF assistant and its chat in the start page's bundle.

**`LazySharedCanvas`** · `src/frontend/features/editor/canvas/LazyCanvas.ts:25-28` · constant · ×1 files · ×1 uses

```ts
export const LazySharedCanvas
```

**`NO_NOTES`** · `src/frontend/features/editor/diff/useReviewSession.ts:26` · constant · ×1 files · ×1 uses

```ts
export const NO_NOTES: ReviewNote[]
```

**`NeovimSelection`** · `src/frontend/features/editor/NeovimEditor.tsx:50` · type · ×1 files · ×1 uses

```tsx
export type NeovimSelection
```

Lines picked in visual mode with the ask keymap, 1-based and inclusive, `text` is those full lines of the file at `path`.

**`NeovimStopped`** · `src/frontend/features/editor/NeovimEditor.tsx:374-383` · function · ×1 files · ×1 uses

```tsx
export function NeovimStopped({ message, action, onAction }: { message?: string; action: string; onAction: () => void })
```

Neovim's stopped page: an optional `message` over one button, filling its positioned parent.

**`ReviewActions`** · `src/frontend/features/editor/diff/useReviewSession.ts:19-24` · type · ×1 files · ×4 uses

```ts
export type ReviewActions
```

**`ReviewNote`** · `src/frontend/features/editor/diff/review.ts:24-27` · interface · ×1 files · ×4 uses

```ts
export interface ReviewNote extends NoteAnchor
```

**`ShellTerminals`** · `src/frontend/features/editor/ShellTerminal.tsx:206-248` · function · ×1 files · ×1 uses

```tsx
export function ShellTerminals({ activeTabId, tabIds }: { activeTabId: string | null; tabIds: readonly string[] })
```

Floating login shells on the backend host, one per tab, for logins with host access on a platform that hosts a terminal.

- A shell starts in the tab's working directory (`useTabWorkingDirectory`: the Pi session, factory task or workbench file the tab shows), else in the home directory
- `t` outside a text field opens the active tab's shell, 2/3 of the screen wide and high. Another tab shows its own shell, or none
- Esc at the prompt or a click beside it hides it, the shell keeps running and `t` shows it again. While a program runs (vim,
  less) Esc is the program's, a double Esc hides the window
- `exit` ends the shell and closes the window, closing its tab hangs it up
- `openAgentTerminal(threadId)` replaces it with the thread's running processes (their tmux session), `t` then shows them again

**`WorkbenchEditor`** · `src/frontend/features/editor/useWorkbenchEditor.ts:35-63` · interface · ×1 files · ×2 uses

```ts
export interface WorkbenchEditor
```

**`anchorAt`** · `src/frontend/features/editor/diff/review.ts:34-45` · function · ×1 files · ×1 uses

```ts
export function anchorAt(path: string, lines: PatchLine[], index: number, side: ReviewSide): NoteAnchor | null
```

Anchor at `lines[index]`, quoting neighbours within the same hunk.

**`diagramView`** · `src/frontend/features/editor/snapViews.tsx:50-57` · constant · ×1 files · ×1 uses

```tsx
export const diagramView
```

**`documentView`** · `src/frontend/features/editor/snapViews.tsx:62-73` · constant · ×1 files · ×1 uses

```tsx
export const documentView
```

A document as its tab shows it: Markdown and text to edit, PDFs with their ink, images.

**`fileView`** · `src/frontend/features/editor/snapViews.tsx:76-82` · constant · ×1 files · ×1 uses

```tsx
export const fileView
```

A file on disk to look at, never to edit: images, plots, PDFs, rendered Markdown.

**`followFileLink`** · `src/frontend/features/editor/useEditorView.ts:22-27` · function · ×1 files · ×1 uses

```ts
export function followFileLink(event: MouseEvent, onNavigate: ((path: string) => void) | undefined): void
```

A click on a rendered `#file:<path>` link hands `<path>` to `onNavigate` instead of changing the URL hash.

**`isToolArtifact`** · `src/frontend/features/editor/useEditorView.ts:13-16` · function · ×1 files · ×1 uses

```ts
export function isToolArtifact(path: string, content: string): boolean
```

Plots, mind maps and diagrams open rendered, their text is the secondary view.

**`locateNote`** · `src/frontend/features/editor/diff/review.ts:48-82` · function · ×1 files · ×1 uses

```ts
export function locateNote(anchor: NoteAnchor, lines: PatchLine[]): number | null
```

Resolve by line text and adjacent same-side context, leaving ambiguous matches outdated.

**`openAgentTerminal`** · `src/frontend/features/editor/ShellTerminal.tsx:23-25` · function · ×1 files · ×1 uses

```tsx
export function openAgentTerminal(threadId: string)
```

Open the active tab's terminal on the running processes of agent thread `threadId`.

**`storeDiagramImage`** · `src/frontend/features/editor/clipboardPaste.ts:28-30` · function · ×1 files · ×1 uses

```ts
export async function storeDiagramImage(path: string, name: string, fence: string): Promise<StoredImage>
```

Store the diagram *fence* as a PDF next to the LaTeX file at *path*, like `storePlotImage`, named after *name*.

**`storeOldScratch`** · `src/frontend/features/editor/canvas/oldScratch.ts:20-29` · function · ×1 files · ×1 uses

```ts
export async function storeOldScratch(): Promise<void>
```

Store the old scratch canvas as `Scratch <date>` under the general canvases.

- It leaves `localStorage` only once the server stored it: a failure, or another tab storing it at the same moment
  under the same name, keeps it for the next start
- A text that is no canvas stays untouched

**`storePlotImage`** · `src/frontend/features/editor/clipboardPaste.ts:23-25` · function · ×1 files · ×1 uses

```ts
export async function storePlotImage(path: string, plot: string): Promise<StoredImage>
```

Store the saved plot *plot* as a still image next to the document at *path*, like `storeClipboardImage`.

**`useDocumentTitle`** · `src/frontend/features/editor/snapViews.tsx:22-25` · function · ×1 files · ×1 uses

```tsx
export function useDocumentTitle({ path, projectSlug, title }: SnapParams): string
```

Name of a document as the sidebar shows it.

**`usePreviewEdits`** · `src/frontend/features/editor/usePreviewEdits.ts:46-105` · function · ×1 files · ×1 uses

```ts
export function usePreviewEdits({ text: storedText, unsaved, editUnsaved, write, refresh, report }: PreviewEditsOptions)
```

The text a preview shows and its `edit` handler. Pass stable callbacks: `edit` changes with them, and the preview renders again.

- Writes run one at a time, overlapping ones could leave the older text on disk
- An edit made on top of one that failed carries both, so it is written over the text the failed one was made from
- After the last write the preview shows the file's text again. While `text` did not follow, it keeps showing what was stored
- When the last write failed, the preview goes back to the file's text at once
- `settled` waits for the edits made so far, false when the last one was not saved

**`useRevealPanelTab`** · `src/frontend/features/editor/FilePanel.tsx:148-150` · function · ×1 files · ×1 uses

```tsx
export function useRevealPanelTab(): (id: string) => void
```

Show a pinned tab of this tab's file panel by its id, expanding the panel; one not pinned yet shows once it is. A held tab keeps the front: a click calls `useFreePanelFront` first.

**`useReviewSession`** · `src/frontend/features/editor/diff/useReviewSession.ts:29-81` · function · ×1 files · ×1 uses

```ts
export function useReviewSession(root: string, review: ReviewTarget | undefined, files: RootDiffFiles["files"], patches: Record<string, FilePatch>)
```

Persisted notes of `root`, the open draft, and delivery to `review` or the clipboard.

**`useWorkbenchEditor`** · `src/frontend/features/editor/useWorkbenchEditor.ts:81-275` · function · ×1 files · ×1 uses

```ts
export function useWorkbenchEditor({ path, enabled, onPathChange, onSaved, onClose, onSelection, onForwardSearch, onNotice }: WorkbenchEditorOptions): WorkbenchEditor
```

One Neovim session over the files of a workbench: the shown file and every other file shown since, as hidden buffers.

- The session starts with the first `path` and learns later ones through `open_file`, loading each from disk once
- While the session is stopped no newly shown file is read or opened, a restart does it
- `reveal` of a file that is not shown keeps its line and column until the owner's `path` reaches that file and Neovim took it
- A `:bnext` in Neovim reports the new buffer to `onPathChange`, the owner's `path` follows
- Saves go to the path Neovim names, over the base it names, one write at a time. The stored text, which may hold a merged change, becomes the synced one
- A file this device renames (`onFileMove`) or any device does (a change event with `moved_to`) is renamed in Neovim, unsaved edits stay
- A restart keeps the first file and the shown one, the other buffers are gone
- `:q` starts a fresh session behind `onClose`: a workbench whose window closed stays mounted and shows again when its file is opened
- Every change of an open file from outside Neovim (the agent, a terminal, another device) is read and, when it differs from its synced text, becomes that text and is pushed into Neovim, the backend merges it into unsaved edits
- Without a running session the change still becomes the synced text, which the rendered pane shows and a restart opens
- A file closed or renamed while it was read is not pushed
- A failed read is left to the file's next change
