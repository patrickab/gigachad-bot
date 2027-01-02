# `src/frontend/features/editor`

Shared views and editors for files and documents in the desktop app: text, canvas, architecture, PDF, diffs, terminals.

Tabs, chats and workbenches open files, the factory screens show a task's changes, and this directory gives them shared views and editors for it. A path is either absolute, meaning a file on the host's disk, or the key of a document stored by the app; that difference decides how its text is saved and followed for changes, and which editor a canvas opens in. Text documents are edited in Neovim, which runs on the backend and is shown through a browser terminal, when the user turned it on (it is off by default) and the backend offers it to the login, else in a plain browser code editor. A Markdown file on disk opened in the side panel or in the Markdown workbench is the exception: `MarkdownEditor.tsx` shows it as a rendered page edited block by block, or as its source, with or without Neovim. Other text files in the side panel are read-only while Neovim is off.

`DocumentEditor.tsx` picks the view for a document by the kind of its path and keeps the editor of a text or a canvas on disk through a rename, while a file link in an agent thread goes to `FilePanel.tsx`, the panel beside a tab's chat, which renders it through `RootFileView.tsx` (canvases and plots in their document editor), follows a rename of the shown file and closes it when it is deleted; in read-only session transcripts file links open nothing. `snapViews.tsx` defines the views that float over the app or dock in that panel. With Neovim, `NeovimEditor.tsx` joins the socket session of `neovimSession.ts`, which holds back the commands that wait for Neovim to start (`neovimProtocol.ts` says which), to the terminal of `neovimDisplay.ts`; the running Neovim holds the unsaved text. `useWorkbenchEditor.ts` keeps several files as buffers of one session and hands changes made on disk to the backend, which merges them into unsaved edits. Terminals live outside React, so hiding or moving a view does not end the session.

Unmounting an editor ends it with what it holds unsaved, so code that closes, replaces or moves a document, or renames its project, first saves it through `openDocuments.ts`, and a refused save keeps it where it is; saving a path or id also saves the editors shown inside it, such as those in a tab or a canvas window. A changed Neovim setting likewise switches an editor only once its text is stored, and Escape in the text editor saves first. In the plain text editor, a save names the text the edit was made from, so the backend merges in changes made elsewhere since; when both changed the same lines it is refused with a message, and a further save replaces the stored text. A save the app makes by itself never brings back a file on disk that was deleted or moved; there a save the user repeats after the refusal writes it anew. The Markdown editor saves by itself through `useMarkdownDocument.ts`: where others changed the same lines their text stays, and the app-wide message of `components/ui/ReplacedTexts.tsx` offers the user's to copy. A text document that fails to load shows an error, and its stored content stays untouched; one that does not exist opens blank in the document editor.

## Boundaries

- Start page code loads the heavy editors only through dynamic imports, most of them in the `Lazy*` modules, some in the file that shows them, such as `FilePanel.tsx`: a static import puts them in the start page's bundle
- Neovim messages must match the backend route `src/backend/routes/neovim.py` on both sides
- A tab gives PDFs, notebooks on disk, and the Markdown and LaTeX files it opens in the workbench surfaces of their own, not `DocumentEditor.tsx`; a floating or docked document view shows a PDF through it

## Where to change

- Support a new file type when opening a document or a file link: `src/frontend/features/editor/DocumentEditor.tsx`, `src/frontend/features/editor/RootFileView.tsx`
- Add a message or command between the app and a running Neovim session: `src/frontend/features/editor/NeovimEditor.tsx`, `src/frontend/features/editor/neovimProtocol.ts`, `src/frontend/features/editor/neovimSession.ts`
- Change how files are switched, renamed or kept in step with disk changes in one Neovim session: `src/frontend/features/editor/useWorkbenchEditor.ts`
- Change what is saved before an editor is closed, moved or switched: `src/frontend/features/editor/openDocuments.ts`
- Change the AI edits of a selection or of the whole text: `src/frontend/features/editor/AssistedConsoleEditor.tsx`, `src/frontend/features/editor/EditorSidebar.tsx`
- Make a tool's documents open rendered instead of as text: `src/frontend/features/editor/useEditorView.ts`

## Parent

- [`src/frontend/features/`](../features.md)

## Contents

| Name                                                               | Description |
| ------------------------------------------------------------------ | --- |
| [`architecture/`](editor/architecture.md)                          | The architecture editor: draw, connect and edit a project's software architecture as a diagram or as text. |
| [`canvas/`](editor/canvas.md)                                      | The infinite drawing canvas: ink, diagrams, text notes, images and live document windows, edited together live. |
| [`diff/`](editor/diff.md)                                          | Code review views: show changed files as a diff, take comments on lines and send or copy them as one review. |
| [`pdf/`](editor/pdf.md)                                            | Working with PDFs: drawing and highlighting on the pages, and an AI assistant that answers questions about them. |
| [`AssistedConsoleEditor.tsx`](editor/AssistedConsoleEditor.tsx.md) | Plain code editor with inline AI edits: Ctrl+I on a selection opens an edit panel between the lines. |
| [`ConsoleEditor.tsx`](editor/ConsoleEditor.tsx.md)                 | Bare browser code editor: a text field over a syntax-highlighted backdrop, with line numbers. |
| [`DockedViews.tsx`](editor/DockedViews.tsx.md)                     | Shows the views docked in a tab as tabs of that tab's side panel. |
| [`DocumentEditor.tsx`](editor/DocumentEditor.tsx.md)               | Picks the right viewer or editor for a document by its path: image, PDF, architecture source, canvas or text. |
| [`DocumentPicker.tsx`](editor/DocumentPicker.tsx.md)               | Search window to attach a document, listing the current project's documents or those of all projects. |
| [`EditorShell.tsx`](editor/EditorShell.tsx.md)                     | Frame of a document editor: an overlay that fills the pane, with a paper or transparent background. |
| [`EditorSidebar.tsx`](editor/EditorSidebar.tsx.md)                 | AI help while editing: a chat sidebar that rewrites the whole document and a panel that rewrites a selection. |
| [`EditorViewSwitch.tsx`](editor/EditorViewSwitch.tsx.md)           | The two switches between a document's text and its rendered view, for ordinary notes and for tool artifacts. |
| [`FilePanel.tsx`](editor/FilePanel.tsx.md)                         | The right side panel of a tab, beside the chat: shows opened files, pinned tabs and other side content. |
| [`FileViewer.tsx`](editor/FileViewer.tsx.md)                       | File finder window: fuzzy search, folder browsing and a preview of the highlighted file. |
| [`InsertVisual.tsx`](editor/InsertVisual.tsx.md)                   | Picker that inserts a saved plot or diagram into the text being edited. |
| [`LazyDocumentEditor.ts`](editor/LazyDocumentEditor.ts.md)         | Loads the document editor on demand, so its viewers and editors stay out of the start page's bundle. |
| [`LazyOCRPanel.ts`](editor/LazyOCRPanel.ts.md)                     | Loads the OCR panel on demand, since it opens only after an OCR drawing. |
| [`MarkdownEditor.tsx`](editor/MarkdownEditor.tsx.md)               | The editor of a Markdown file in the file panel: its rendered page, edited block by block, or its source text. |
| [`NeovimEditor.tsx`](editor/NeovimEditor.tsx.md)                   | Runs Neovim in the browser: a terminal connected to a Neovim process on the backend, plus its view. |
| [`OCRPanel.tsx`](editor/OCRPanel.tsx.md)                           | Full-pane panel that turns an image into LaTeX: streamed text to edit, rendered preview and an AI edit chat. |
| [`RawFileView.tsx`](editor/RawFileView.tsx.md)                     | Read-only view of an image or PDF file on disk that refreshes when the file changes. |
| [`RootFileView.tsx`](editor/RootFileView.tsx.md)                   | Shows a file from disk in the tab's side panel by its type, and offers a read-only preview of any file. |
| [`ShellTerminal.tsx`](editor/ShellTerminal.tsx.md)                 | Floating terminal windows, one per tab, running a login shell on the backend host. |
| [`TextDocumentEditor.tsx`](editor/TextDocumentEditor.tsx.md)       | Editor for text documents with edit and rendered preview, in Neovim or in the browser's code editor. |
| [`clipboardPaste.ts`](editor/clipboardPaste.ts.md)                 | Pastes from the clipboard into LaTeX and Markdown files, storing screenshots as image files near them. |
| [`neovimDisplay.ts`](editor/neovimDisplay.ts.md)                   | The browser terminal that shows a Neovim session and passes keys and size changes to it. |
| [`neovimProtocol.ts`](editor/neovimProtocol.ts.md)                 | Defines the JSON messages between the browser and a Neovim session on the backend. |
| [`neovimSession.ts`](editor/neovimSession.ts.md)                   | One live Neovim session in the browser: its socket to the backend and the commands waiting for it. |
| [`openDocuments.ts`](editor/openDocuments.ts.md)                   | Lets code that closes, replaces or moves a document first have its open editors save their unsaved text. |
| [`snapViews.tsx`](editor/snapViews.tsx.md)                         | Defines the editor's floating views: drawing canvases, C4 diagrams, documents and files on disk. |
| [`terminalSlot.ts`](editor/terminalSlot.ts.md)                     | Places a running terminal in the page: attaches, focuses, resizes and recolours it, shared by Neovim and shell. |
| [`terminalTheme.ts`](editor/terminalTheme.ts.md)                   | Derives terminal colours and fonts from the app theme, for the Neovim and shell terminals. |
| [`useEditorView.ts`](editor/useEditorView.ts.md)                   | Decides whether a text document opens as source or rendered, and follows file links in a rendered preview. |
| [`useMarkdownDocument.ts`](editor/useMarkdownDocument.ts.md)       | One Markdown file on disk, edited in its rendered page or as text. Both save by themselves, and changes made elsewhere… |
| [`useOcrStream.ts`](editor/useOcrStream.ts.md)                     | Streams the LaTeX a model reads from an image into editable text. |
| [`usePreviewEdits.ts`](editor/usePreviewEdits.ts.md)               | Stores edits made in a rendered Markdown preview straight to the file, and says what the preview shows meanwhile. |
| [`useWorkbenchEditor.ts`](editor/useWorkbenchEditor.ts.md)         | Edits several files in one Neovim session, keeping its buffers in step with the disk, renames and the shown file. |

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/content/markdown/`](../components/content/markdown.md)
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
- [`src/frontend/lib/settings/`](../lib/settings.md)
- [`src/frontend/packages/chat-ui/src/`](../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/app/share/`](../app/share.md)
- [`src/frontend/features/conversation/composer/`](conversation/composer.md)
- [`src/frontend/features/conversation/preview/`](conversation/preview.md)
- [`src/frontend/features/factory/`](factory.md)
- [`src/frontend/features/mobile/canvas/`](mobile/canvas.md)
- [`src/frontend/features/mobile/files/`](mobile/files.md)
- [`src/frontend/features/mobile/review/`](mobile/review.md)
- [`src/frontend/features/mobile/thread/`](mobile/thread.md)
- [`src/frontend/features/pi/`](pi.md)
- [`src/frontend/features/workbench/`](workbench.md)
- [`src/frontend/features/zettelkasten/`](zettelkasten.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useLeaveOnceSaved`](editor/openDocuments.ts.md#interface-useLeaveOnceSaved) | function | ×7 | ×7 | A function that runs `leave`, which ends the editors of the document at `path`, once they are saved, and answers its… | `src/frontend/features/editor/openDocuments.ts:67-86` |
| [`PinnedPanel`](editor/FilePanel.tsx.md#interface-PinnedPanel) | function | ×6 | ×14 | Keep `children` in the tab's file panel as pinned tab `id`; with `onClose` the tab has a close button. | `src/frontend/features/editor/FilePanel.tsx:695-734` |
| [`EnclosingDocument`](editor/openDocuments.ts.md#interface-EnclosingDocument) | function | ×4 | ×8 | Counts every editor in `children` as shown inside the document at `path`, which may also be the id of a tab or canvas… | `src/frontend/features/editor/openDocuments.ts:17-21` |
| [`FilePanel`](editor/FilePanel.tsx.md#interface-FilePanel) | function | ×4 | ×8 | Show `children` as the owner of the tab's file panel, closing the previous owner. `width` px replaces the width the… | `src/frontend/features/editor/FilePanel.tsx:654-686` |
| [`usePanelView`](editor/FilePanel.tsx.md#interface-usePanelView) | function | ×4 | ×5 | Pinned tab `id` as a view to open and leave again: `show` mounts its `PinnedPanel`, `unmount` takes it away. Without… | `src/frontend/features/editor/FilePanel.tsx:207-218` |
| [`useRevealPanelTab`](editor/FilePanel.tsx.md#interface-useRevealPanelTab) | function | ×4 | ×4 | Show a pinned tab by its id, expanding the panel; one not pinned yet shows once it is. | `src/frontend/features/editor/FilePanel.tsx:169-171` |
| [`BranchDiffFile`](editor/diff/branchPatch.ts.md#interface-BranchDiffFile) | interface | ×3 | ×5 |  | `src/frontend/features/editor/diff/branchPatch.ts:6-16` |
| [`NeovimEditor`](editor/NeovimEditor.tsx.md#interface-NeovimEditor) | function | ×3 | ×3 | Show `terminal` here. Keys stop at this element, so app shortcuts never steal them. | `src/frontend/features/editor/NeovimEditor.tsx:168-181` |
| [`useBranchReview`](editor/diff/useBranchDiff.ts.md#interface-useBranchReview) | function | ×3 | ×3 | The review of `files` as the diff views take it: the comments `storedNotes` holds, sent to `target`. | `src/frontend/features/editor/diff/useBranchDiff.ts:102-107` |
| [`useOpenFile`](editor/FilePanel.tsx.md#interface-useOpenFile) | function | ×3 | ×3 | Open an absolute file path in this tab's file panel, at 1-based `line` when given (in Neovim). | `src/frontend/features/editor/FilePanel.tsx:159-161` |
| [`usePanelTabShown`](editor/FilePanel.tsx.md#interface-usePanelTabShown) | function | ×3 | ×3 | Whether pinned tab `id` is in front and the panel is not collapsed. It knows nothing of a hidden app tab or page. | `src/frontend/features/editor/FilePanel.tsx:221-224` |
| [`useReviewNotes`](editor/diff/review.ts.md#interface-useReviewNotes) | function | ×3 | ×3 | The pending notes of `root`, kept across reloads. | `src/frontend/features/editor/diff/review.ts:119-130` |
| [`useSavesOnMove`](editor/openDocuments.ts.md#interface-useSavesOnMove) | function | ×3 | ×3 | Let `saveOpenDocument(path)` run `save`, which answers false when the text was not stored and tells the user why. | `src/frontend/features/editor/openDocuments.ts:24-33` |
| [`InsertVisual`](editor/InsertVisual.tsx.md#interface-InsertVisual) | function | ×2 | ×2 |  | `src/frontend/features/editor/InsertVisual.tsx:35-82` |
| [`LazyDiffViewer`](editor/diff/LazyDiffViewer.ts.md#interface-LazyDiffViewer) | constant | ×2 | ×2 |  | `src/frontend/features/editor/diff/LazyDiffViewer.ts:6-9` |
| [`NeovimCommand`](editor/neovimProtocol.ts.md#interface-NeovimCommand) | type | ×2 | ×2 | What the app asks of a session. `open_file`, `renamed` and `set_content` wait while it is being opened, the others need… | `src/frontend/features/editor/neovimProtocol.ts:4-20` |
| [`PanelLauncher`](editor/FilePanel.tsx.md#interface-PanelLauncher) | function | ×2 | ×2 | Keep the tab of pinned panel `id` in the row while mounted, whether or not that panel is there. `onOpen` runs on every… | `src/frontend/features/editor/FilePanel.tsx:737-743` |
| [`canvasView`](editor/snapViews.tsx.md#interface-canvasView) | constant | ×2 | ×4 |  | `src/frontend/features/editor/snapViews.tsx:33-42` |
| [`loadDiagram`](editor/InsertVisual.tsx.md#interface-loadDiagram) | function | ×2 | ×2 |  | `src/frontend/features/editor/InsertVisual.tsx:31-33` |
| [`saveOpenDocument`](editor/openDocuments.ts.md#interface-saveOpenDocument) | function | ×2 | ×2 | Save what the open editors of `path` and those inside it hold unsaved. False when one could not: the document then has… | `src/frontend/features/editor/openDocuments.ts:52-54` |
| [`useBarePanel`](editor/FilePanel.tsx.md#interface-useBarePanel) | function | ×2 | ×3 | Whether a `bare` `FilePanel` is open, and its setter for the user: opening also brings an open but covered one to the… | `src/frontend/features/editor/FilePanel.tsx:184-193` |
| [`useBranchDiff`](editor/diff/useBranchDiff.ts.md#interface-useBranchDiff) | function | ×2 | ×2 | The files of the diff `read` answers, undefined until the first answer. | `src/frontend/features/editor/diff/useBranchDiff.ts:27-68` |
| [`useNeovimInEditor`](editor/openDocuments.ts.md#interface-useNeovimInEditor) | function | ×2 | ×2 | Whether the editor of `path` runs in Neovim. It follows a changed setting, whoever changed it, once `useSavesOnMove`… | `src/frontend/features/editor/openDocuments.ts:92-103` |
| [`useNeovimTerminal`](editor/NeovimEditor.tsx.md#interface-useNeovimTerminal) | function | ×2 | ×2 | Run one backend Neovim session for `document`, its first buffer. | `src/frontend/features/editor/NeovimEditor.tsx:56-159` |
| [`CHAT_PANEL_WIDTH_PX`](editor/FilePanel.tsx.md#interface-CHAT_PANEL_WIDTH_PX) | constant | ×1 | ×1 |  | `src/frontend/features/editor/FilePanel.tsx:37` |
| [`CanvasCaptureContext`](editor/canvas/LazyCanvas.ts.md#interface-CanvasCaptureContext) | constant | ×1 | ×2 | Receives every canvas screenshot as a PNG, e.g. to attach it to a chat. Here, so that its provider stays out of the… | `src/frontend/features/editor/canvas/LazyCanvas.ts:8` |
| [`ConsoleEditor`](editor/ConsoleEditor.tsx.md#interface-ConsoleEditor) | function | ×1 | ×1 |  | `src/frontend/features/editor/ConsoleEditor.tsx:72-168` |
| [`DiffSurface`](editor/diff/DiffSurface.tsx.md#interface-DiffSurface) | function | ×1 | ×1 | - `files` is undefined until a list was read and keeps its identity while unchanged; `unavailable` says why there is no… | `src/frontend/features/editor/diff/DiffSurface.tsx:108-231` |
| [`DockedViews`](editor/DockedViews.tsx.md#interface-DockedViews) | function | ×1 | ×1 |  | `src/frontend/features/editor/DockedViews.tsx:28-36` |
| [`DocumentPicker`](editor/DocumentPicker.tsx.md#interface-DocumentPicker) | function | ×1 | ×1 |  | `src/frontend/features/editor/DocumentPicker.tsx:21-70` |
| [`Draft`](editor/diff/useReviewSession.ts.md#interface-Draft) | type | ×1 | ×1 | `noteId` is null for a new note. | `src/frontend/features/editor/diff/useReviewSession.ts:12` |
| [`FilePanelProvider`](editor/FilePanel.tsx.md#interface-FilePanelProvider) | function | ×1 | ×2 | Holds the file panel of one app tab and the file opened in it, which it follows through renames and closes when… | `src/frontend/features/editor/FilePanel.tsx:238-468` |
| [`FilePanelSlot`](editor/FilePanel.tsx.md#interface-FilePanelSlot) | function | ×1 | ×1 | The panel itself. It must directly follow the tab's main surface, whose width it shares. | `src/frontend/features/editor/FilePanel.tsx:476-578` |
| [`FilePanelToggle`](editor/FilePanel.tsx.md#interface-FilePanelToggle) | function | ×1 | ×1 | Opens the collapsed or empty file panel; not there while the panel shows, which has its own toggle. | `src/frontend/features/editor/FilePanel.tsx:581-585` |
| [`FileViewer`](editor/FileViewer.tsx.md#interface-FileViewer) | function | ×1 | ×1 | ArrowRight opens the highlighted folder, ArrowLeft goes up. | `src/frontend/features/editor/FileViewer.tsx:105-193` |
| [`LOAD_MESSAGES`](editor/FilePanel.tsx.md#interface-LOAD_MESSAGES) | constant | ×1 | ×1 |  | `src/frontend/features/editor/FilePanel.tsx:745-750` |
| [`LazyAnnotatedPdfViewer`](editor/pdf/LazyAnnotatedPdfViewer.ts.md#interface-LazyAnnotatedPdfViewer) | constant | ×1 | ×1 |  | `src/frontend/features/editor/pdf/LazyAnnotatedPdfViewer.ts:6` |
| [`LazyArchitectureWindow`](editor/architecture/LazyArchitectureWindow.ts.md#interface-LazyArchitectureWindow) | constant | ×1 | ×1 |  | `src/frontend/features/editor/architecture/LazyArchitectureWindow.ts:6-9` |
| [`LazyBranchDiff`](editor/diff/LazyDiffViewer.ts.md#interface-LazyBranchDiff) | constant | ×1 | ×1 |  | `src/frontend/features/editor/diff/LazyDiffViewer.ts:11-14` |
| [`LazyDocumentEditor`](editor/LazyDocumentEditor.ts.md#interface-LazyDocumentEditor) | constant | ×1 | ×2 |  | `src/frontend/features/editor/LazyDocumentEditor.ts:6` |
| [`LazyOCRPanel`](editor/LazyOCRPanel.ts.md#interface-LazyOCRPanel) | constant | ×1 | ×1 |  | `src/frontend/features/editor/LazyOCRPanel.ts:6-9` |
| [`LazyPdfAssistant`](editor/pdf/LazyPdfAssistant.ts.md#interface-LazyPdfAssistant) | constant | ×1 | ×2 |  | `src/frontend/features/editor/pdf/LazyPdfAssistant.ts:6-9` |
| [`LazySharedCanvas`](editor/canvas/LazyCanvas.ts.md#interface-LazySharedCanvas) | constant | ×1 | ×1 |  | `src/frontend/features/editor/canvas/LazyCanvas.ts:16` |
| [`MarkdownEditor`](editor/MarkdownEditor.tsx.md#interface-MarkdownEditor) | function | ×1 | ×1 |  | `src/frontend/features/editor/MarkdownEditor.tsx:53-149` |
| [`MarkdownPageView`](editor/MarkdownEditor.tsx.md#interface-MarkdownPageView) | interface | ×1 | ×1 | What an owner lays over the rendered page, e.g. comments. | `src/frontend/features/editor/MarkdownEditor.tsx:24-29` |
| [`NO_NOTES`](editor/diff/useReviewSession.ts.md#interface-NO_NOTES) | constant | ×1 | ×1 |  | `src/frontend/features/editor/diff/useReviewSession.ts:21` |
| [`NeovimSelection`](editor/NeovimEditor.tsx.md#interface-NeovimSelection) | type | ×1 | ×1 |  | `src/frontend/features/editor/NeovimEditor.tsx:34` |
| [`NeovimStopped`](editor/NeovimEditor.tsx.md#interface-NeovimStopped) | function | ×1 | ×1 | Fills its positioned parent with one button and why Neovim is not running. | `src/frontend/features/editor/NeovimEditor.tsx:184-193` |
| [`PanelOpener`](editor/FilePanel.tsx.md#interface-PanelOpener) | type | ×1 | ×1 | Who opens something in the panel. What the user opens comes to the front; what the app opens does too, except over a… | `src/frontend/features/editor/FilePanel.tsx:48` |
| [`ReviewActions`](editor/diff/useReviewSession.ts.md#interface-ReviewActions) | type | ×1 | ×4 |  | `src/frontend/features/editor/diff/useReviewSession.ts:14-19` |
| [`ReviewButton`](editor/diff/ReviewAnnotations.tsx.md#interface-ReviewButton) | function | ×1 | ×1 | Hands the comments of a diff over, from its top row. | `src/frontend/features/editor/diff/ReviewAnnotations.tsx:10-19` |
| [`ReviewNote`](editor/diff/review.ts.md#interface-ReviewNote) | interface | ×1 | ×4 |  | `src/frontend/features/editor/diff/review.ts:22-25` |
| [`ShellTerminals`](editor/ShellTerminal.tsx.md#interface-ShellTerminals) | function | ×1 | ×1 | The floating login shells of all tabs, for logins with host access. | `src/frontend/features/editor/ShellTerminal.tsx:202-244` |
| [`WorkbenchEditor`](editor/useWorkbenchEditor.ts.md#interface-WorkbenchEditor) | interface | ×1 | ×1 |  | `src/frontend/features/editor/useWorkbenchEditor.ts:36-55` |
| [`anchorAt`](editor/diff/review.ts.md#interface-anchorAt) | function | ×1 | ×1 |  | `src/frontend/features/editor/diff/review.ts:31-42` |
| [`diagramView`](editor/snapViews.tsx.md#interface-diagramView) | constant | ×1 | ×1 |  | `src/frontend/features/editor/snapViews.tsx:54-62` |
| [`documentView`](editor/snapViews.tsx.md#interface-documentView) | constant | ×1 | ×1 | A document as its tab shows it: Markdown and text to edit, PDFs with their ink, images. | `src/frontend/features/editor/snapViews.tsx:67-79` |
| [`fileView`](editor/snapViews.tsx.md#interface-fileView) | constant | ×1 | ×1 | A file on disk to look at, never to edit: images, plots, PDFs, rendered Markdown. | `src/frontend/features/editor/snapViews.tsx:82-88` |
| [`locateNote`](editor/diff/review.ts.md#interface-locateNote) | function | ×1 | ×1 | The index of the note's line in `lines`, null when it is gone or ambiguous. | `src/frontend/features/editor/diff/review.ts:45-79` |
| [`openAgentTerminal`](editor/ShellTerminal.tsx.md#interface-openAgentTerminal) | function | ×1 | ×1 | Open the active tab's terminal on the running processes of agent thread `threadId`. | `src/frontend/features/editor/ShellTerminal.tsx:20-22` |
| [`saveIfOpen`](editor/openDocuments.ts.md#interface-saveIfOpen) | function | ×1 | ×1 | `saveOpenDocument`, but null without an open editor, so that leaving can start at once. | `src/frontend/features/editor/openDocuments.ts:42-44` |
| [`saveProjectDocuments`](editor/openDocuments.ts.md#interface-saveProjectDocuments) | function | ×1 | ×1 | `saveOpenDocument` of every document a rename of project `slug` moves. Null without an open one, so the rename can… | `src/frontend/features/editor/openDocuments.ts:57-59` |
| [`storeDiagramImage`](editor/clipboardPaste.ts.md#interface-storeDiagramImage) | function | ×1 | ×1 | Store the diagram *fence* as a PDF next to the LaTeX file at *path*, named after *name*. | `src/frontend/features/editor/clipboardPaste.ts:26-28` |
| [`storeOldScratch`](editor/canvas/oldScratch.ts.md#interface-storeOldScratch) | function | ×1 | ×1 | Stores it as `Scratch &lt;date>`. It leaves `localStorage` only once the server stored it; text `parseCanvasDoc` refuses… | `src/frontend/features/editor/canvas/oldScratch.ts:14-23` |
| [`storePlotImage`](editor/clipboardPaste.ts.md#interface-storePlotImage) | function | ×1 | ×1 | Store the saved plot *plot* as a still image next to the document at *path*. | `src/frontend/features/editor/clipboardPaste.ts:21-23` |
| [`useCollaborativeCanvas`](editor/canvas/useCollaborativeCanvas.ts.md#interface-useCollaborativeCanvas) | function | ×1 | ×1 |  | `src/frontend/features/editor/canvas/useCollaborativeCanvas.ts:72-243` |
| [`useDocumentTitle`](editor/snapViews.tsx.md#interface-useDocumentTitle) | function | ×1 | ×1 | Name of a document as the sidebar shows it. | `src/frontend/features/editor/snapViews.tsx:22-25` |
| [`useLiveBranchDiff`](editor/diff/useBranchDiff.ts.md#interface-useLiveBranchDiff) | function | ×1 | ×1 | The diff `read` answers, live while it shows in the app tab in front: read again whenever a file, a commit or a branch… | `src/frontend/features/editor/diff/useBranchDiff.ts:71-99` |
| [`useOwnerPanel`](editor/FilePanel.tsx.md#interface-useOwnerPanel) | function | ×1 | ×1 | What the tab itself opens in its panel: whether that is in front there and not collapsed, and `open`, which brings it… | `src/frontend/features/editor/FilePanel.tsx:174-181` |
| [`useReviewSession`](editor/diff/useReviewSession.ts.md#interface-useReviewSession) | function | ×1 | ×1 | `send` clears the notes it sent to `review`; without `review` it copies them and keeps them. | `src/frontend/features/editor/diff/useReviewSession.ts:24-75` |
| [`useWorkbenchEditor`](editor/useWorkbenchEditor.ts.md#interface-useWorkbenchEditor) | function | ×1 | ×1 | Edit the file at `path` in Neovim. Files shown before stay open as hidden buffers of the same session, with their… | `src/frontend/features/editor/useWorkbenchEditor.ts:66-248` |

**`useLeaveOnceSaved`** · `src/frontend/features/editor/openDocuments.ts:67-86` · function · ×7 files · ×7 uses

```ts
export function useLeaveOnceSaved(path: string | undefined)
```

A function that runs `leave`, which ends the editors of the document at `path`, once they are saved, and answers its result.

- Without an open editor `leave` runs at once
- It does not run, and the answer is null, when a save is refused, whose editor shows why, or when meanwhile the view went on to another document, went away or was asked to leave again

**`PinnedPanel`** · `src/frontend/features/editor/FilePanel.tsx:695-734` · function · ×6 files · ×14 uses

```tsx
export function PinnedPanel({ id, label, icon, place, isActive = false, onClose, isHeld = false, isCentered = false, detach, revealKey = null, children }: {
  id: string
  label: string
  icon: LucideIcon
  place: TabPlace
  isActive?: boolean
  onClose?: () => void
  isHeld?: boolean
  isCentered?: boolean
  detach?: TabDetach
  revealKey?: string | null
  children: ReactNode
})
```

Keep `children` in the tab's file panel as pinned tab `id`; with `onClose` the tab has a close button.

- A new non-null `revealKey` reveals it as opened by the app, see `PanelOpener`. For the user: `usePanelView` or `useRevealPanelTab`
- `isHeld`: the app opens nothing over it once it was revealed, picked or pressed
- `isCentered`: it takes the main surface's place while it shows, until the user pulls it off

**`EnclosingDocument`** · `src/frontend/features/editor/openDocuments.ts:17-21` · function · ×4 files · ×8 uses

```ts
export function EnclosingDocument({ path, children }: { path: string; children: ReactNode })
```

Counts every editor in `children` as shown inside the document at `path`, which may also be the id of a tab or canvas window.

**`FilePanel`** · `src/frontend/features/editor/FilePanel.tsx:654-686` · function · ×4 files · ×8 uses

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

Show `children` as the owner of the tab's file panel, closing the previous owner. `width` px replaces the width the user dragged last.

`bare` is for owners with their own reopen control, which hold their state in `useBarePanel`: the header has no label, and its toggle closes them.

**`usePanelView`** · `src/frontend/features/editor/FilePanel.tsx:207-218` · function · ×4 files · ×5 uses

```tsx
export function usePanelView(id: string, show: () => void, unmount?: () => void): PanelView
```

Pinned tab `id` as a view to open and leave again: `show` mounts its `PinnedPanel`, `unmount` takes it away. Without `unmount` closing only hides the tab, for one whose content goes on.

**`useRevealPanelTab`** · `src/frontend/features/editor/FilePanel.tsx:169-171` · function · ×4 files · ×4 uses

```tsx
export function useRevealPanelTab(): (id: string, openedBy: PanelOpener) => void
```

Show a pinned tab by its id, expanding the panel; one not pinned yet shows once it is.

**`BranchDiffFile`** · `src/frontend/features/editor/diff/branchPatch.ts:6-16` · interface · ×3 files · ×5 uses

```ts
export interface BranchDiffFile
```

**`NeovimEditor`** · `src/frontend/features/editor/NeovimEditor.tsx:168-181` · function · ×3 files · ×3 uses

```tsx
export function NeovimEditor({ terminal, status, onRestart, className }: {
  terminal: TerminalHandle | null
  status: NeovimStatus
  onRestart: () => void
  className?: string
})
```

Show `terminal` here. Keys stop at this element, so app shortcuts never steal them.

**`useBranchReview`** · `src/frontend/features/editor/diff/useBranchDiff.ts:102-107` · function · ×3 files · ×3 uses

```ts
export function useBranchReview(storedNotes: StoredReviewNotes, files: BranchDiffFile[] | undefined, target: ReviewTarget)
```

The review of `files` as the diff views take it: the comments `storedNotes` holds, sent to `target`.

**`useOpenFile`** · `src/frontend/features/editor/FilePanel.tsx:159-161` · function · ×3 files · ×3 uses

```tsx
export function useOpenFile(): (path: string, line?: number) => void
```

Open an absolute file path in this tab's file panel, at 1-based `line` when given (in Neovim).

**`usePanelTabShown`** · `src/frontend/features/editor/FilePanel.tsx:221-224` · function · ×3 files · ×3 uses

```tsx
export function usePanelTabShown(id: string): boolean
```

Whether pinned tab `id` is in front and the panel is not collapsed. It knows nothing of a hidden app tab or page.

**`useReviewNotes`** · `src/frontend/features/editor/diff/review.ts:119-130` · function · ×3 files · ×3 uses

```ts
export function useReviewNotes(root: string): StoredReviewNotes
```

The pending notes of `root`, kept across reloads.

**`useSavesOnMove`** · `src/frontend/features/editor/openDocuments.ts:24-33` · function · ×3 files · ×3 uses

```ts
export function useSavesOnMove(path: string, save: () => Promise<boolean>)
```

Let `saveOpenDocument(path)` run `save`, which answers false when the text was not stored and tells the user why.

**`InsertVisual`** · `src/frontend/features/editor/InsertVisual.tsx:35-82` · function · ×2 files · ×2 uses

```tsx
export function InsertVisual({ projectSlug, onPlot, onDiagram, onError, isIconOnly = false }: InsertVisualProps)
```

**`LazyDiffViewer`** · `src/frontend/features/editor/diff/LazyDiffViewer.ts:6-9` · constant · ×2 files · ×2 uses

```ts
export const LazyDiffViewer
```

**`NeovimCommand`** · `src/frontend/features/editor/neovimProtocol.ts:4-20` · type · ×2 files · ×2 uses

```ts
export type NeovimCommand
```

What the app asks of a session. `open_file`, `renamed` and `set_content` wait while it is being opened, the others need it open.

**`PanelLauncher`** · `src/frontend/features/editor/FilePanel.tsx:737-743` · function · ×2 files · ×2 uses

```tsx
export function PanelLauncher({ id, label, icon, place, onOpen }: Launcher)
```

Keep the tab of pinned panel `id` in the row while mounted, whether or not that panel is there. `onOpen` runs on every click, also while it is.

**`canvasView`** · `src/frontend/features/editor/snapViews.tsx:33-42` · constant · ×2 files · ×4 uses

```tsx
export const canvasView
```

**`loadDiagram`** · `src/frontend/features/editor/InsertVisual.tsx:31-33` · function · ×2 files · ×2 uses

```tsx
export async function loadDiagram(path: string): Promise<string>
```

**`saveOpenDocument`** · `src/frontend/features/editor/openDocuments.ts:52-54` · function · ×2 files · ×2 uses

```ts
export async function saveOpenDocument(path: string): Promise<boolean>
```

Save what the open editors of `path` and those inside it hold unsaved. False when one could not: the document then has to stay where it is.

**`useBarePanel`** · `src/frontend/features/editor/FilePanel.tsx:184-193` · function · ×2 files · ×3 uses

```tsx
export function useBarePanel(isOpenFromStart: boolean): [isOpen: boolean, setOpenByUser: (isOpen: boolean) => Opening]
```

Whether a `bare` `FilePanel` is open, and its setter for the user: opening also brings an open but covered one to the front. One open from the start was opened by the app.

**`useBranchDiff`** · `src/frontend/features/editor/diff/useBranchDiff.ts:27-68` · function · ×2 files · ×2 uses

```ts
export function useBranchDiff(read: () => Promise<BranchChanges>, revision: string | number, isEnabled: boolean): { files: BranchDiffFile[] | undefined; error: string }
```

The files of the diff `read` answers, undefined until the first answer.

- Reads only while `isEnabled`, and again when `revision` changed; the files read last stay until the new ones arrive
- `read` must keep its identity: a new one means another diff

**`useNeovimInEditor`** · `src/frontend/features/editor/openDocuments.ts:92-103` · function · ×2 files · ×2 uses

```ts
export function useNeovimInEditor(path: string): boolean
```

Whether the editor of `path` runs in Neovim. It follows a changed setting, whoever changed it, once `useSavesOnMove` stored the text.
A refused save keeps the editor as it is until the setting changes again or the document is opened anew.

**`useNeovimTerminal`** · `src/frontend/features/editor/NeovimEditor.tsx:56-159` · function · ×2 files · ×2 uses

```tsx
export function useNeovimTerminal(document: NeovimDocument | null, save: (text: string, path: string, base: string) => Promise<string>, onQuit: (restart: () => void) => void, options: NeovimOptions = {})
```

Run one backend Neovim session for `document`, its first buffer.

- The session lives until this unmounts, `document` becomes null or its key changes, also while no `NeovimEditor` shows it. All of these discard unsaved edits
- `:w` of any buffer calls `save`. `base` is the stored text `text` was made from; the buffer takes the resolved text, a rejection shows in Neovim and the edits stay unsaved
- `:q` calls `onQuit`, whose `restart` starts a fresh session
- `send` is false when the session did not take the command
- `unsaved` holds the text of each Markdown buffer with unsaved edits, by path
- `saveUnsaved(path)` saves that buffer like `:w` and rejects with the reason when the text was not stored. Without a session there is nothing to save

**`CHAT_PANEL_WIDTH_PX`** · `src/frontend/features/editor/FilePanel.tsx:37` · constant · ×1 files · ×1 uses

```tsx
export const CHAT_PANEL_WIDTH_PX
```

**`CanvasCaptureContext`** · `src/frontend/features/editor/canvas/LazyCanvas.ts:8` · constant · ×1 files · ×2 uses

```ts
export const CanvasCaptureContext
```

Receives every canvas screenshot as a PNG, e.g. to attach it to a chat. Here, so that its provider stays out of the canvas bundle.

**`ConsoleEditor`** · `src/frontend/features/editor/ConsoleEditor.tsx:72-168` · function · ×1 files · ×1 uses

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

**`DiffSurface`** · `src/frontend/features/editor/diff/DiffSurface.tsx:108-231` · function · ×1 files · ×1 uses

```tsx
export function DiffSurface({ files, root, review, unavailable, editing, renderAsk, onClose, isShown = true, start, heading, headerAction }: {
  files: DiffSurfaceFile[] | undefined
  root: string
  review: DiffReview
  unavailable?: string
  editing?: DiffEditing
  renderAsk?: (props: AskProps) => ReactNode
  /** Closes the diff: the button in its top row, or the user shuts the sidebar on its files. Without it, or while a file is edited, shutting the sidebar only hides the files. Keep it stable. */
  onClose?: () => void
  /** False while e.g. another panel tab hides it or its panel shuts: the sidebar is then given back. */
  isShown?: boolean
  start?: DiffStartChoice
  /** What the diff compares, at the left of its top row. */
  heading?: string
  headerAction?: ReactNode
})
```

- `files` is undefined until a list was read and keeps its identity while unchanged; `unavailable` says why there is no diff
- `root` names the folder or branch
- Comments whose line or file left the diff show above their file or under the tree
- Left and right arrows jump between comments

**`DockedViews`** · `src/frontend/features/editor/DockedViews.tsx:28-36` · function · ×1 files · ×1 uses

```tsx
export function DockedViews()
```

**`DocumentPicker`** · `src/frontend/features/editor/DocumentPicker.tsx:21-70` · function · ×1 files · ×1 uses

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

**`Draft`** · `src/frontend/features/editor/diff/useReviewSession.ts:12` · type · ×1 files · ×1 uses

```ts
export type Draft
```

`noteId` is null for a new note.

**`FilePanelProvider`** · `src/frontend/features/editor/FilePanel.tsx:238-468` · function · ×1 files · ×2 uses

```tsx
export function FilePanelProvider({ onOpenInWorkbench, children }: { onOpenInWorkbench?: (path: string) => void; children: ReactNode })
```

Holds the file panel of one app tab and the file opened in it, which it follows through renames and closes when deleted. `onOpenInWorkbench` opens a file in the workbench of a tab of its own.

**`FilePanelSlot`** · `src/frontend/features/editor/FilePanel.tsx:476-578` · function · ×1 files · ×1 uses

```tsx
export function FilePanelSlot()
```

The panel itself. It must directly follow the tab's main surface, whose width it shares.

**`FilePanelToggle`** · `src/frontend/features/editor/FilePanel.tsx:581-585` · function · ×1 files · ×1 uses

```tsx
export function FilePanelToggle()
```

Opens the collapsed or empty file panel; not there while the panel shows, which has its own toggle.

**`FileViewer`** · `src/frontend/features/editor/FileViewer.tsx:105-193` · function · ×1 files · ×1 uses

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
  rowState,
}: FileViewerProps)
```

ArrowRight opens the highlighted folder, ArrowLeft goes up.

**`LOAD_MESSAGES`** · `src/frontend/features/editor/FilePanel.tsx:745-750` · constant · ×1 files · ×1 uses

```tsx
export const LOAD_MESSAGES: Record<FileLoadFailure, string>
```

**`LazyAnnotatedPdfViewer`** · `src/frontend/features/editor/pdf/LazyAnnotatedPdfViewer.ts:6` · constant · ×1 files · ×1 uses

```ts
export const LazyAnnotatedPdfViewer
```

**`LazyArchitectureWindow`** · `src/frontend/features/editor/architecture/LazyArchitectureWindow.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyArchitectureWindow
```

**`LazyBranchDiff`** · `src/frontend/features/editor/diff/LazyDiffViewer.ts:11-14` · constant · ×1 files · ×1 uses

```ts
export const LazyBranchDiff
```

**`LazyDocumentEditor`** · `src/frontend/features/editor/LazyDocumentEditor.ts:6` · constant · ×1 files · ×2 uses

```ts
export const LazyDocumentEditor
```

**`LazyOCRPanel`** · `src/frontend/features/editor/LazyOCRPanel.ts:6-9` · constant · ×1 files · ×1 uses

```ts
export const LazyOCRPanel
```

**`LazyPdfAssistant`** · `src/frontend/features/editor/pdf/LazyPdfAssistant.ts:6-9` · constant · ×1 files · ×2 uses

```ts
export const LazyPdfAssistant
```

**`LazySharedCanvas`** · `src/frontend/features/editor/canvas/LazyCanvas.ts:16` · constant · ×1 files · ×1 uses

```ts
export const LazySharedCanvas
```

**`MarkdownEditor`** · `src/frontend/features/editor/MarkdownEditor.tsx:53-149` · function · ×1 files · ×1 uses

```tsx
export function MarkdownEditor({ path, projectSlug, onNavigate, at = null, bottomPadding = 0, renderOver }: MarkdownEditorProps)
```

**`MarkdownPageView`** · `src/frontend/features/editor/MarkdownEditor.tsx:24-29` · interface · ×1 files · ×1 uses

```tsx
export interface MarkdownPageView
```

What an owner lays over the rendered page, e.g. comments.

**`NO_NOTES`** · `src/frontend/features/editor/diff/useReviewSession.ts:21` · constant · ×1 files · ×1 uses

```ts
export const NO_NOTES: ReviewNote[]
```

**`NeovimSelection`** · `src/frontend/features/editor/NeovimEditor.tsx:34` · type · ×1 files · ×1 uses

```tsx
export type NeovimSelection
```

**`NeovimStopped`** · `src/frontend/features/editor/NeovimEditor.tsx:184-193` · function · ×1 files · ×1 uses

```tsx
export function NeovimStopped({ message, action, onAction }: { message?: string; action: string; onAction: () => void })
```

Fills its positioned parent with one button and why Neovim is not running.

**`PanelOpener`** · `src/frontend/features/editor/FilePanel.tsx:48` · type · ×1 files · ×1 uses

```tsx
export type PanelOpener
```

Who opens something in the panel. What the user opens comes to the front; what the app opens does too, except over a held tab (a docked canvas).

**`ReviewActions`** · `src/frontend/features/editor/diff/useReviewSession.ts:14-19` · type · ×1 files · ×4 uses

```ts
export type ReviewActions
```

**`ReviewButton`** · `src/frontend/features/editor/diff/ReviewAnnotations.tsx:10-19` · function · ×1 files · ×1 uses

```tsx
export function ReviewButton({ label, count, isBusy, onClick }: { label: string; count: number; isBusy: boolean; onClick: () => void })
```

Hands the comments of a diff over, from its top row.

**`ReviewNote`** · `src/frontend/features/editor/diff/review.ts:22-25` · interface · ×1 files · ×4 uses

```ts
export interface ReviewNote extends NoteAnchor
```

**`ShellTerminals`** · `src/frontend/features/editor/ShellTerminal.tsx:202-244` · function · ×1 files · ×1 uses

```tsx
export function ShellTerminals({ activeTabId, tabIds }: { activeTabId: string | null; tabIds: readonly string[] })
```

The floating login shells of all tabs, for logins with host access.

- `t` outside a text field opens the active tab's shell. It starts in the folder of the session, task or file the tab shows, else in the home directory
- Esc at the prompt or a click beside the window hides it. The shell keeps running and `t` shows it again
- `exit` or closing the tab ends the shell
- `openAgentTerminal` replaces it with the thread's running processes

**`WorkbenchEditor`** · `src/frontend/features/editor/useWorkbenchEditor.ts:36-55` · interface · ×1 files · ×1 uses

```ts
export interface WorkbenchEditor
```

**`anchorAt`** · `src/frontend/features/editor/diff/review.ts:31-42` · function · ×1 files · ×1 uses

```ts
export function anchorAt(path: string, lines: PatchLine[], index: number, side: ReviewSide): NoteAnchor | null
```

**`diagramView`** · `src/frontend/features/editor/snapViews.tsx:54-62` · constant · ×1 files · ×1 uses

```tsx
export const diagramView
```

**`documentView`** · `src/frontend/features/editor/snapViews.tsx:67-79` · constant · ×1 files · ×1 uses

```tsx
export const documentView
```

A document as its tab shows it: Markdown and text to edit, PDFs with their ink, images.

**`fileView`** · `src/frontend/features/editor/snapViews.tsx:82-88` · constant · ×1 files · ×1 uses

```tsx
export const fileView
```

A file on disk to look at, never to edit: images, plots, PDFs, rendered Markdown.

**`locateNote`** · `src/frontend/features/editor/diff/review.ts:45-79` · function · ×1 files · ×1 uses

```ts
export function locateNote(anchor: NoteAnchor, lines: PatchLine[]): number | null
```

The index of the note's line in `lines`, null when it is gone or ambiguous.

**`openAgentTerminal`** · `src/frontend/features/editor/ShellTerminal.tsx:20-22` · function · ×1 files · ×1 uses

```tsx
export function openAgentTerminal(threadId: string)
```

Open the active tab's terminal on the running processes of agent thread `threadId`.

**`saveIfOpen`** · `src/frontend/features/editor/openDocuments.ts:42-44` · function · ×1 files · ×1 uses

```ts
export function saveIfOpen(path: string): Promise<boolean> | null
```

`saveOpenDocument`, but null without an open editor, so that leaving can start at once.

**`saveProjectDocuments`** · `src/frontend/features/editor/openDocuments.ts:57-59` · function · ×1 files · ×1 uses

```ts
export function saveProjectDocuments(slug: string): Promise<boolean> | null
```

`saveOpenDocument` of every document a rename of project `slug` moves. Null without an open one, so the rename can start at once.

**`storeDiagramImage`** · `src/frontend/features/editor/clipboardPaste.ts:26-28` · function · ×1 files · ×1 uses

```ts
export async function storeDiagramImage(path: string, name: string, fence: string): Promise<StoredImage>
```

Store the diagram *fence* as a PDF next to the LaTeX file at *path*, named after *name*.

**`storeOldScratch`** · `src/frontend/features/editor/canvas/oldScratch.ts:14-23` · function · ×1 files · ×1 uses

```ts
export async function storeOldScratch(): Promise<void>
```

Stores it as `Scratch <date>`. It leaves `localStorage` only once the server stored it; text `parseCanvasDoc` refuses stays.

**`storePlotImage`** · `src/frontend/features/editor/clipboardPaste.ts:21-23` · function · ×1 files · ×1 uses

```ts
export async function storePlotImage(path: string, plot: string): Promise<StoredImage>
```

Store the saved plot *plot* as a still image next to the document at *path*.

**`useCollaborativeCanvas`** · `src/frontend/features/editor/canvas/useCollaborativeCanvas.ts:72-243` · function · ×1 files · ×1 uses

```ts
export function useCollaborativeCanvas(endpoint: CanvasEndpoint): CollaborativeCanvas
```

**`useDocumentTitle`** · `src/frontend/features/editor/snapViews.tsx:22-25` · function · ×1 files · ×1 uses

```tsx
export function useDocumentTitle({ path, projectSlug, title }: SnapParams): string
```

Name of a document as the sidebar shows it.

**`useLiveBranchDiff`** · `src/frontend/features/editor/diff/useBranchDiff.ts:71-99` · function · ×1 files · ×1 uses

```ts
export function useLiveBranchDiff(read: () => Promise<BranchChanges>, checkout: string | null, isShown: boolean): { files: BranchDiffFile[] | undefined; error: string }
```

The diff `read` answers, live while it shows in the app tab in front: read again whenever a file, a commit or a branch of `checkout` changes.

**`useOwnerPanel`** · `src/frontend/features/editor/FilePanel.tsx:174-181` · function · ×1 files · ×1 uses

```tsx
export function useOwnerPanel(): { isShown: boolean; open: (show: () => void) => Opening }
```

What the tab itself opens in its panel: whether that is in front there and not collapsed, and `open`, which brings it there by `show` without losing text of a file in its place, and answers whether it came.

**`useReviewSession`** · `src/frontend/features/editor/diff/useReviewSession.ts:24-75` · function · ×1 files · ×1 uses

```ts
export function useReviewSession({ notes, update: updateNotes }: StoredReviewNotes, review: ReviewTarget | undefined, files: RootDiffFiles["files"], patches: Record<string, FilePatch>)
```

`send` clears the notes it sent to `review`; without `review` it copies them and keeps them.

**`useWorkbenchEditor`** · `src/frontend/features/editor/useWorkbenchEditor.ts:66-248` · function · ×1 files · ×1 uses

```ts
export function useWorkbenchEditor({ path, enabled, onPathChange, onSaved, onClose, onSelection, onForwardSearch, onNotice }: WorkbenchEditorOptions): WorkbenchEditor
```

Edit the file at `path` in Neovim. Files shown before stay open as hidden buffers of the same session, with their unsaved edits.

- The session lives until this unmounts, whether or not the editor is on screen. `:q`, a restart and unmounting discard unsaved edits
- `:w` writes the file, merged with what others wrote since. A refused write leaves the edits unsaved in Neovim
- A change of an open file on disk is merged into its unsaved edits, which stay unsaved. Where both changed a line, the disk wins
- A renamed file keeps its buffer and unsaved edits
- `saveAll` does not bring a deleted file back and rejects when it has unsaved edits, a repeated `:w` writes it anew
