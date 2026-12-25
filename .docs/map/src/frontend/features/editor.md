# `src/frontend/features/editor`

Shared views and editors for files and documents in the desktop app: text, canvas, architecture, PDF, diffs, terminals.

Tabs, chats and workbenches open files, the factory screens show a task's changes, and this directory gives them shared views and editors for it. A path is either absolute, meaning a file on the host's disk, or the key of a document stored by the app; that difference decides how its text is saved and followed for changes, and which editor a canvas opens in. Text documents are edited in Neovim, which runs on the backend and is shown through a browser terminal, when the user turned it on (it is off by default) and the backend offers it to the login. Otherwise documents open in a plain browser code editor, and the side panel shows text read-only.

`DocumentEditor.tsx` picks the view for a document by its path, while a file link in an agent thread goes to `FilePanel.tsx`, the panel beside a tab's chat, which renders it through `RootFileView.tsx`; in read-only session transcripts file links open nothing. With Neovim, `NeovimEditor.tsx` runs the session that holds the unsaved text; `useWorkbenchEditor.ts` keeps several files as buffers of one session and hands changes made on disk to the backend, which merges them into unsaved edits. Terminals live outside React, so hiding or moving a view does not end the session, but closing the document discards unsaved edits. In the plain text editor, a save names the text the edit was made from, so the backend merges in changes made elsewhere since; when both changed the same lines it is refused with a message, and a further save replaces the stored text. A text document that fails to load shows an error, and its stored content stays untouched; one that does not exist opens blank in the document editor.

## Boundaries

- Start page code loads the heavy editors only through dynamic imports, most of them in the `Lazy*` modules, some in the file that shows them, such as `FilePanel.tsx`: a static import puts them in the start page's bundle
- Neovim messages must match the backend route `src/backend/routes/neovim.py` on both sides
- PDFs, notebooks on disk, and Markdown and LaTeX files a tab opens in the workbench do not pass through `DocumentEditor.tsx`: the tab gives them surfaces of their own

## Where to change

- Support a new file type when opening a document or a file link: `src/frontend/features/editor/DocumentEditor.tsx`, `src/frontend/features/editor/RootFileView.tsx`
- Add a message or command between the app and a running Neovim session: `src/frontend/features/editor/NeovimEditor.tsx`, `src/frontend/features/editor/neovimProtocol.ts`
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
| [`DocumentEditor.tsx`](editor/DocumentEditor.tsx.md)               | Picks the right viewer or editor for a document by its path: image, architecture source, canvas or text. |
| [`DocumentPicker.tsx`](editor/DocumentPicker.tsx.md)               | Search window to attach a document, listing the current project's documents or those of all projects. |
| [`EditorShell.tsx`](editor/EditorShell.tsx.md)                     | Frame of a document editor: an overlay that fills the pane, with a paper or transparent background. |
| [`EditorSidebar.tsx`](editor/EditorSidebar.tsx.md)                 | AI help while editing: a chat sidebar that rewrites the whole document and a panel that rewrites a selection. |
| [`EditorViewSwitch.tsx`](editor/EditorViewSwitch.tsx.md)           | The two switches between a document's text and its rendered view, for ordinary notes and for tool artifacts. |
| [`FilePanel.tsx`](editor/FilePanel.tsx.md)                         | The right side panel of a tab, beside the chat: shows opened files, pinned tabs and other side content. |
| [`FileViewer.tsx`](editor/FileViewer.tsx.md)                       | File finder window: fuzzy search, folder browsing and a preview of the highlighted file. |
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
| [`terminalSlot.ts`](editor/terminalSlot.ts.md)                     | Places a running terminal in the page: attaches, focuses, resizes and recolours it, shared by Neovim and shell. |
| [`terminalTheme.ts`](editor/terminalTheme.ts.md)                   | Derives terminal colours and fonts from the app theme, for the Neovim and shell terminals. |
| [`useEditorView.ts`](editor/useEditorView.ts.md)                   | Decides whether a text document opens as source or rendered, and recognises plots, mind maps and diagrams. |
| [`useOcrStream.ts`](editor/useOcrStream.ts.md)                     | Streams the LaTeX a model reads from an image into editable text. |
| [`usePreviewEdits.ts`](editor/usePreviewEdits.ts.md)               | Edits made in a rendered Markdown preview, written straight to the file: for the workbench and for the document editor… |
| [`useWorkbenchEditor.ts`](editor/useWorkbenchEditor.ts.md)         | Edits several files in one Neovim session, keeping its buffers in step with the disk, renames and the shown file. |

## Imports from

- [`src/frontend/components/content/`](../components/content.md)
- [`src/frontend/components/diagram/`](../components/diagram.md)
- [`src/frontend/components/ui/`](../components/ui.md)
- [`src/frontend/components/ui/file-tree/`](../components/ui/file-tree.md)
- [`src/frontend/contexts/`](../contexts.md)
- [`src/frontend/features/navigation/`](navigation.md)
- [`src/frontend/features/notebook/`](notebook.md)
- [`src/frontend/hooks/`](../hooks.md)
- [`src/frontend/lib/`](../lib.md)
- [`src/frontend/lib/client/`](../lib/client.md)
- [`src/frontend/lib/domain/`](../lib/domain.md)
- [`src/frontend/lib/platform/`](../lib/platform.md)
- [`src/frontend/lib/settings/`](../lib/settings.md)
- [`src/frontend/packages/chat-ui/src/`](../packages/chat-ui/src.md)

## Imported by

- [`src/frontend/app/_components/`](../app/_components.md)
- [`src/frontend/app/share/`](../app/share.md)
- [`src/frontend/features/chat/composer/`](chat/composer.md)
- [`src/frontend/features/chat/preview/`](chat/preview.md)
- [`src/frontend/features/factory/`](factory.md)
- [`src/frontend/features/mobile/files/`](mobile/files.md)
- [`src/frontend/features/mobile/review/`](mobile/review.md)
- [`src/frontend/features/mobile/thread/`](mobile/thread.md)
- [`src/frontend/features/pi/`](pi.md)
- [`src/frontend/features/workbench/`](workbench.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PinnedPanel`](editor/FilePanel.tsx.md#interface-PinnedPanel) | function | ×7 | ×16 | Keep `children` in the tab's file panel as pinned tab `id`, before whatever `FilePanel` shows. Alone it shows in the… | `src/frontend/features/editor/FilePanel.tsx:402-433` |
| [`BranchDiffFile`](editor/diff/branchPatch.ts.md#interface-BranchDiffFile) | interface | ×6 | ×13 | One file of a branch's diff, shaped like a changed file of a root diff. | `src/frontend/features/editor/diff/branchPatch.ts:10-21` |
| [`FilePanel`](editor/FilePanel.tsx.md#interface-FilePanel) | function | ×5 | ×10 | Show `children` in the tab's file panel. The header holds the collapse toggle in the panel's top-left corner, then… | `src/frontend/features/editor/FilePanel.tsx:364-393` |
| [`PanelLauncher`](editor/FilePanel.tsx.md#interface-PanelLauncher) | function | ×4 | ×4 | Keep the tab of pinned panel `id` in the row while mounted. `onOpen` runs on every click, also while the panel is open;… | `src/frontend/features/editor/FilePanel.tsx:436-442` |
| [`useReviewSession`](editor/diff/useReviewSession.ts.md#interface-useReviewSession) | function | ×4 | ×4 | Persisted notes of `root`, the open draft, and delivery to `review` or the clipboard. | `src/frontend/features/editor/diff/useReviewSession.ts:29-81` |
| [`NeovimEditor`](editor/NeovimEditor.tsx.md#interface-NeovimEditor) | function | ×3 | ×3 | Show `terminal` here. Keys stop at this element, so app shortcuts never steal them. | `src/frontend/features/editor/NeovimEditor.tsx:310-323` |
| [`parseBranchDiff`](editor/diff/branchPatch.ts.md#interface-parseBranchDiff) | function | ×3 | ×3 | The `files` of a branch diff answer, in its order, each with its section of the diff (the backend takes the diff… | `src/frontend/features/editor/diff/branchPatch.ts:65-79` |
| [`useOpenFile`](editor/FilePanel.tsx.md#interface-useOpenFile) | function | ×3 | ×3 | Open an absolute file path in this tab's file panel, at 1-based `line` when given (in Neovim). | `src/frontend/features/editor/FilePanel.tsx:108-110` |
| [`usePanelTabShown`](editor/FilePanel.tsx.md#interface-usePanelTabShown) | function | ×3 | ×3 | Whether pinned tab `id` is the shown one and the panel is not collapsed. A hidden tab stays mounted, so its content… | `src/frontend/features/editor/FilePanel.tsx:118-121` |
| [`FilePatch`](editor/diff/useRootDiff.ts.md#interface-FilePatch) | type | ×2 | ×2 |  | `src/frontend/features/editor/diff/useRootDiff.ts:11` |
| [`LazyDocumentEditor`](editor/LazyDocumentEditor.ts.md#interface-LazyDocumentEditor) | constant | ×2 | ×2 | Own module, like LazyAnnotatedPdfViewer: a static import would put every document viewer and editor in the start page's… | `src/frontend/features/editor/LazyDocumentEditor.ts:6-9` |
| [`ReviewTarget`](editor/diff/useReviewSession.ts.md#interface-ReviewTarget) | type | ×2 | ×2 | Review delivery callback and receiver availability. | `src/frontend/features/editor/diff/useReviewSession.ts:14` |
| [`useCanvasView`](editor/canvas/useCanvasView.ts.md#interface-useCanvasView) | function | ×2 | ×2 | Own which canvas or architecture a tab's canvas mode shows; selecting one clears the other. | `src/frontend/features/editor/canvas/useCanvasView.ts:24-49` |
| [`useNeovimTerminal`](editor/NeovimEditor.tsx.md#interface-useNeovimTerminal) | function | ×2 | ×2 | Run one backend Neovim session for `document`, which is its first buffer. | `src/frontend/features/editor/NeovimEditor.tsx:95-301` |
| [`ARTIFACT_FILL`](editor/useEditorView.ts.md#interface-ARTIFACT_FILL) | constant | ×1 | ×1 | Classes that let a tool artifact's figure take its container: `cqh` is the container's height, which the map and… | `src/frontend/features/editor/useEditorView.ts:24` |
| [`BranchDiff`](editor/diff/BranchDiff.tsx.md#interface-BranchDiff) | function | ×1 | ×1 | A branch's changes as the editor's diff view shows a checkout's: the changed files as a tree, one section per file,… | `src/frontend/features/editor/diff/BranchDiff.tsx:51-116` |
| [`CanvasCaptureContext`](editor/canvas/LazyCanvas.ts.md#interface-CanvasCaptureContext) | constant | ×1 | ×2 | Receives every canvas screenshot as a PNG, beside the clipboard copy, e.g. to attach it to the canvas's chat. Here, not… | `src/frontend/features/editor/canvas/LazyCanvas.ts:7` |
| [`DocumentPicker`](editor/DocumentPicker.tsx.md#interface-DocumentPicker) | function | ×1 | ×1 | Searchable document list scoped to the project or all documents. Left arrow toggles scope. | `src/frontend/features/editor/DocumentPicker.tsx:21-70` |
| [`Draft`](editor/diff/useReviewSession.ts.md#interface-Draft) | type | ×1 | ×1 | New note when noteId is null, otherwise an existing note. | `src/frontend/features/editor/diff/useReviewSession.ts:17` |
| [`FilePanelProvider`](editor/FilePanel.tsx.md#interface-FilePanelProvider) | function | ×1 | ×2 | Own one tab's right file panel, which shares the width with the chat. | `src/frontend/features/editor/FilePanel.tsx:137-221` |
| [`FilePanelSlot`](editor/FilePanel.tsx.md#interface-FilePanelSlot) | function | ×1 | ×1 | The panel itself, placed right after the tab's main surface: the right `SidePanel`. | `src/frontend/features/editor/FilePanel.tsx:231-276` |
| [`FilePanelToggle`](editor/FilePanel.tsx.md#interface-FilePanelToggle) | function | ×1 | ×1 | Top bar toggle opening the collapsed or empty file panel. Expanded, the panel's own corner holds the toggle. | `src/frontend/features/editor/FilePanel.tsx:279-283` |
| [`FileViewer`](editor/FileViewer.tsx.md#interface-FileViewer) | function | ×1 | ×1 | File picker with fuzzy search, directory drill-down (ArrowRight in, ArrowLeft up) and the highlighted file previewed in… | `src/frontend/features/editor/FileViewer.tsx:93-180` |
| [`LOAD_MESSAGES`](editor/FilePanel.tsx.md#interface-LOAD_MESSAGES) | constant | ×1 | ×2 |  | `src/frontend/features/editor/FilePanel.tsx:444-449` |
| [`LazyAnnotatedPdfViewer`](editor/pdf/LazyAnnotatedPdfViewer.ts.md#interface-LazyAnnotatedPdfViewer) | constant | ×1 | ×1 | Own module, like LazyPdfViewer: a static import would pull react-pdf and pdf.js into every importer's bundle. | `src/frontend/features/editor/pdf/LazyAnnotatedPdfViewer.ts:6-9` |
| [`LazyArchitectureWindow`](editor/architecture/LazyArchitectureWindow.ts.md#interface-LazyArchitectureWindow) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would pull React Flow, libavoid and the diagram surface into… | `src/frontend/features/editor/architecture/LazyArchitectureWindow.ts:6-9` |
| [`LazyBranchDiff`](editor/diff/LazyDiffViewer.ts.md#interface-LazyBranchDiff) | constant | ×1 | ×1 |  | `src/frontend/features/editor/diff/LazyDiffViewer.ts:12-15` |
| [`LazyCanvasWorkspace`](editor/canvas/LazyCanvas.ts.md#interface-LazyCanvasWorkspace) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would pull the canvas editor (ink, camera, attachments,… | `src/frontend/features/editor/canvas/LazyCanvas.ts:10-13` |
| [`LazyDiffViewer`](editor/diff/LazyDiffViewer.ts.md#interface-LazyDiffViewer) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: a static import would put the diff and review surfaces in the start page's… | `src/frontend/features/editor/diff/LazyDiffViewer.ts:7-10` |
| [`LazyOCRPanel`](editor/LazyOCRPanel.ts.md#interface-LazyOCRPanel) | constant | ×1 | ×1 | Own module, like LazyAnnotatedPdfViewer: the OCR panel opens only after an OCR drawing, a static import would put it in… | `src/frontend/features/editor/LazyOCRPanel.ts:6-9` |
| [`LazyPdfAssistant`](editor/pdf/LazyPdfAssistant.ts.md#interface-LazyPdfAssistant) | constant | ×1 | ×2 | Own module, like LazyAnnotatedPdfViewer: a static import would put the PDF assistant and its chat in the start page's… | `src/frontend/features/editor/pdf/LazyPdfAssistant.ts:6-9` |
| [`LazySharedCanvas`](editor/canvas/LazyCanvas.ts.md#interface-LazySharedCanvas) | constant | ×1 | ×1 |  | `src/frontend/features/editor/canvas/LazyCanvas.ts:25-28` |
| [`NO_NOTES`](editor/diff/useReviewSession.ts.md#interface-NO_NOTES) | constant | ×1 | ×1 |  | `src/frontend/features/editor/diff/useReviewSession.ts:26` |
| [`NeovimCommand`](editor/neovimProtocol.ts.md#interface-NeovimCommand) | type | ×1 | ×1 | What the app asks of a running session. | `src/frontend/features/editor/neovimProtocol.ts:4-18` |
| [`NeovimSelection`](editor/NeovimEditor.tsx.md#interface-NeovimSelection) | type | ×1 | ×1 | Lines picked in visual mode with the ask keymap, 1-based and inclusive, `text` is those full lines of the file at… | `src/frontend/features/editor/NeovimEditor.tsx:47` |
| [`NeovimStopped`](editor/NeovimEditor.tsx.md#interface-NeovimStopped) | function | ×1 | ×1 | Neovim's stopped page: an optional `message` over one button, filling its positioned parent. | `src/frontend/features/editor/NeovimEditor.tsx:326-335` |
| [`RawFileView`](editor/RawFileView.tsx.md#interface-RawFileView) | function | ×1 | ×1 | Image and PDF render from the raw file URL, the way the file finder previews them. | `src/frontend/features/editor/RawFileView.tsx:12-22` |
| [`ReviewActions`](editor/diff/useReviewSession.ts.md#interface-ReviewActions) | type | ×1 | ×4 |  | `src/frontend/features/editor/diff/useReviewSession.ts:19-24` |
| [`ReviewNote`](editor/diff/review.ts.md#interface-ReviewNote) | interface | ×1 | ×4 |  | `src/frontend/features/editor/diff/review.ts:24-27` |
| [`ShellTerminals`](editor/ShellTerminal.tsx.md#interface-ShellTerminals) | function | ×1 | ×1 | Floating login shells on the backend host, one per tab, for logins with host access on a platform that hosts a terminal. | `src/frontend/features/editor/ShellTerminal.tsx:231-273` |
| [`anchorAt`](editor/diff/review.ts.md#interface-anchorAt) | function | ×1 | ×1 | Anchor at `lines[index]`, quoting neighbours within the same hunk. | `src/frontend/features/editor/diff/review.ts:34-45` |
| [`followFileLink`](editor/useEditorView.ts.md#interface-followFileLink) | function | ×1 | ×1 | A click on a rendered `#file:&lt;path>` link hands `&lt;path>` to `onNavigate` instead of changing the URL hash. | `src/frontend/features/editor/useEditorView.ts:27-32` |
| [`isToolArtifact`](editor/useEditorView.ts.md#interface-isToolArtifact) | function | ×1 | ×1 | Plots, mind maps and diagrams open rendered, their text is the secondary view. | `src/frontend/features/editor/useEditorView.ts:19-21` |
| [`locateNote`](editor/diff/review.ts.md#interface-locateNote) | function | ×1 | ×1 | Resolve by line text and adjacent same-side context, leaving ambiguous matches outdated. | `src/frontend/features/editor/diff/review.ts:48-82` |
| [`openAgentTerminal`](editor/ShellTerminal.tsx.md#interface-openAgentTerminal) | function | ×1 | ×1 | Open the active tab's terminal on the running processes of agent thread `threadId`. | `src/frontend/features/editor/ShellTerminal.tsx:23-25` |
| [`usePreviewEdits`](editor/usePreviewEdits.ts.md#interface-usePreviewEdits) | function | ×1 | ×1 | The text a preview shows and its `edit` handler. Pass stable callbacks: `edit` changes with them, and the preview… | `src/frontend/features/editor/usePreviewEdits.ts:39-81` |
| [`useRevealPanelTab`](editor/FilePanel.tsx.md#interface-useRevealPanelTab) | function | ×1 | ×1 | Show a pinned tab of this tab's file panel by its id, expanding the panel; one not pinned yet shows once it is. | `src/frontend/features/editor/FilePanel.tsx:113-115` |
| [`useWorkbenchEditor`](editor/useWorkbenchEditor.ts.md#interface-useWorkbenchEditor) | function | ×1 | ×1 | One Neovim session over the files of a workbench: the shown file and every other file shown since, as hidden buffers. | `src/frontend/features/editor/useWorkbenchEditor.ts:70-255` |

**`PinnedPanel`** · `src/frontend/features/editor/FilePanel.tsx:402-433` · function · ×7 files · ×16 uses

```tsx
export function PinnedPanel({ id, label, icon, order, isActive = false, onClose, revealKey = null, children }: {
  id: string
  label: string
  icon: LucideIcon
  order: number
  isActive?: boolean
  onClose?: () => void
  revealKey?: string | null
  children: ReactNode
})
```

Keep `children` in the tab's file panel as pinned tab `id`, before whatever `FilePanel` shows. Alone it shows in the same card with only its tab.

- Pinned tabs sort by `order`; with `onClose` the tab has a close button
- Opening a file switches to the file's tab, the pinned tabs stay one click away
- A new non-null `revealKey` (the newest `/btw` question) shows this tab and expands the panel

**`BranchDiffFile`** · `src/frontend/features/editor/diff/branchPatch.ts:10-21` · interface · ×6 files · ×13 uses

```ts
export interface BranchDiffFile
```

One file of a branch's diff, shaped like a changed file of a root diff.

**`FilePanel`** · `src/frontend/features/editor/FilePanel.tsx:364-393` · function · ×5 files · ×10 uses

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
- `bare` keeps only the toggle and `actions`, the toggle then closes through `onClose`, for owners with their own reopen control (PDF chat, workbench chat)

**`PanelLauncher`** · `src/frontend/features/editor/FilePanel.tsx:436-442` · function · ×4 files · ×4 uses

```tsx
export function PanelLauncher({ id, label, icon, order, onOpen }: Launcher)
```

Keep the tab of pinned panel `id` in the row while mounted. `onOpen` runs on every click, also while the panel is open; an open one is shown by the row itself.

**`useReviewSession`** · `src/frontend/features/editor/diff/useReviewSession.ts:29-81` · function · ×4 files · ×4 uses

```ts
export function useReviewSession(root: string, review: ReviewTarget | undefined, files: RootDiffFiles["files"], patches: Record<string, FilePatch>)
```

Persisted notes of `root`, the open draft, and delivery to `review` or the clipboard.

**`NeovimEditor`** · `src/frontend/features/editor/NeovimEditor.tsx:310-323` · function · ×3 files · ×3 uses

```tsx
export function NeovimEditor({ terminal, status, onRestart, className }: {
  terminal: NeovimTerminal | null
  status: NeovimStatus
  onRestart: () => void
  className?: string
})
```

Show `terminal` here. Keys stop at this element, so app shortcuts never steal them.

**`parseBranchDiff`** · `src/frontend/features/editor/diff/branchPatch.ts:65-79` · function · ×3 files · ×3 uses

```ts
export function parseBranchDiff({ diff, files, omitted = [] }: Pick<FactoryTaskDiff, "diff" | "files" | "omitted">, previous: readonly BranchDiffFile[] = []): BranchDiffFile[]
```

The `files` of a branch diff answer, in its order, each with its section of the diff (the backend takes the
diff without renames, so one path names one section). Files in `omitted` are too large to show.
A file equal to one in `previous` (path, counts, stamp) is that same object, so its rendered lines are not rebuilt.

**`useOpenFile`** · `src/frontend/features/editor/FilePanel.tsx:108-110` · function · ×3 files · ×3 uses

```tsx
export function useOpenFile(): (path: string, line?: number) => void
```

Open an absolute file path in this tab's file panel, at 1-based `line` when given (in Neovim).

**`usePanelTabShown`** · `src/frontend/features/editor/FilePanel.tsx:118-121` · function · ×3 files · ×3 uses

```tsx
export function usePanelTabShown(id: string): boolean
```

Whether pinned tab `id` is the shown one and the panel is not collapsed. A hidden tab stays mounted, so its content asks here before it loads.

**`FilePatch`** · `src/frontend/features/editor/diff/useRootDiff.ts:11` · type · ×2 files · ×2 uses

```ts
export type FilePatch
```

**`LazyDocumentEditor`** · `src/frontend/features/editor/LazyDocumentEditor.ts:6-9` · constant · ×2 files · ×2 uses

```ts
export const LazyDocumentEditor
```

Own module, like LazyAnnotatedPdfViewer: a static import would put every document viewer and editor in the start page's bundle.

**`ReviewTarget`** · `src/frontend/features/editor/diff/useReviewSession.ts:14` · type · ×2 files · ×2 uses

```ts
export type ReviewTarget
```

Review delivery callback and receiver availability.

**`useCanvasView`** · `src/frontend/features/editor/canvas/useCanvasView.ts:24-49` · function · ×2 files · ×2 uses

```ts
export function useCanvasView(): CanvasViewState
```

Own which canvas or architecture a tab's canvas mode shows; selecting one clears the other.

**`useNeovimTerminal`** · `src/frontend/features/editor/NeovimEditor.tsx:95-301` · function · ×2 files · ×2 uses

```tsx
export function useNeovimTerminal(document: NeovimDocument | null, save: (text: string, path: string, base: string) => Promise<string>, onQuit: () => void, options: NeovimOptions = {})
```

Run one backend Neovim session for `document`, which is its first buffer.

- `:w` of any buffer calls `save(text, path, base)`, whose resolved text replaces that buffer if it differs. `base` is the stored text `text` was made from, to save over
- Yanks (`y`) and deletes (`x`, `d`, `c`) are copied to the browser clipboard
- Esc in normal mode gives focus back to the app (`leave`): the closest focusable element around the terminal, else the page
- `:q` with exit code 0 calls `onQuit`
- `send(command)` sends a `NeovimCommand`, true when the session took it, false without a session
  - `open_file` shows the buffer of another file, loading it from disk when it is not open yet. With `line` the cursor goes to that 1-based line and 0-based UTF-8 byte `column` (0 without one), also when the file is already shown. The buffer shown before
    stays loaded with its unsaved edits, nothing is saved. Sent while the session connects it waits for the socket
  - `set_content` hands text that is already on disk to the buffer of `path`, hidden or shown. While the session is opening the latest text per path waits for the open frame
    - An unmodified buffer is replaced (one undo step) and stays unmodified
    - A modified buffer gets the text merged into its unsaved edits, the agent's lines win where both changed, and stays modified
  - `renamed` renames the buffer of `from` (kept while connecting too), keeping its text and unsaved edits. A changed `document.path` under the same `key` renames the buffer of the previous path
  - `insert_lines` inserts lines below the cursor of the shown buffer, `insert_frame` a Beamer frame after the frame under the cursor (at the cursor outside one), cursor on its title. Both false while the session is not open
- Neovim's `p` and `"+p` ask the browser clipboard (`clipboard_read`). A screenshot is stored in the image folder next to the shown LaTeX or Markdown file and pasted as its reference, text as text, a failure is shown in Neovim. Ctrl+Shift+V of a screenshot is stored the same way and sent as `insert_image` with its placeholder path, filling an `example-image` placeholder on the cursor line
- Unmounting or a new `document.key` discards unsaved edits
- A `notebook` document's buffer is virtual (never read from or written to disk), `:w` still calls `save`. Shift+Enter and Ctrl+Enter are sent as `<S-CR>` and `<C-CR>`, the cell they ran arrives as `run_cell`
- App events (`NeovimEvent`) go to their handler in `options.on`

**`ARTIFACT_FILL`** · `src/frontend/features/editor/useEditorView.ts:24` · constant · ×1 files · ×1 uses

```ts
export const ARTIFACT_FILL
```

Classes that let a tool artifact's figure take its container: `cqh` is the container's height, which the map and diagram read as their own, instead of the inline chat size.

**`BranchDiff`** · `src/frontend/features/editor/diff/BranchDiff.tsx:51-116` · function · ×1 files · ×1 uses

```tsx
export function BranchDiff({ files, root, review }: { files: BranchDiffFile[] | undefined; root: string; review: BranchDiffReview })
```

A branch's changes as the editor's diff view shows a checkout's: the changed files as a tree, one section per file,
unified or split, laid out like `DiffViewer`. `files` come parsed by `parseBranchDiff` (undefined while the first read runs).

- `root` names the branch in the tree's label
- Selected code offers a comment on its line; comments show under their line, those whose line or file left the diff
  above their file or under the tree

**`CanvasCaptureContext`** · `src/frontend/features/editor/canvas/LazyCanvas.ts:7` · constant · ×1 files · ×2 uses

```ts
export const CanvasCaptureContext
```

Receives every canvas screenshot as a PNG, beside the clipboard copy, e.g. to attach it to the canvas's chat. Here, not beside the screenshot code, so its provider stays out of the canvas bundle.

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

Searchable document list scoped to the project or all documents. Left arrow toggles scope.

**`Draft`** · `src/frontend/features/editor/diff/useReviewSession.ts:17` · type · ×1 files · ×1 uses

```ts
export type Draft
```

New note when noteId is null, otherwise an existing note.

**`FilePanelProvider`** · `src/frontend/features/editor/FilePanel.tsx:137-221` · function · ×1 files · ×2 uses

```tsx
export function FilePanelProvider({ children }: { children: ReactNode })
```

Own one tab's right file panel, which shares the width with the chat.

- One `FilePanel` shows at a time, opening another closes the shown one
- Each `PinnedPanel` adds a tab before it, the header then switches between them
- `openFile` shows a file root path, e.g. a file link in a Pi answer. With Neovim a text file opened while one is shown becomes another buffer of its session
- Collapsing hides the panel and keeps its content (Neovim keeps running), opening something expands it

**`FilePanelSlot`** · `src/frontend/features/editor/FilePanel.tsx:231-276` · function · ×1 files · ×1 uses

```tsx
export function FilePanelSlot()
```

The panel itself, placed right after the tab's main surface: the right `SidePanel`.

- Opens at the share of the width the two share last dragged on this device (half at first), never wider than the drag limit
- Closed or collapsed it eases shut and stays mounted, so the slot keeps its portal content
- The owner's slot comes before the pinned tabs': while a pinned tab shows, only the owner's header stays in it
- Without an owner the header is the slot's own, so a button in it keeps the focus while the tabs change

**`FilePanelToggle`** · `src/frontend/features/editor/FilePanel.tsx:279-283` · function · ×1 files · ×1 uses

```tsx
export function FilePanelToggle()
```

Top bar toggle opening the collapsed or empty file panel. Expanded, the panel's own corner holds the toggle.

**`FileViewer`** · `src/frontend/features/editor/FileViewer.tsx:93-180` · function · ×1 files · ×1 uses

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
}: FileViewerProps)
```

File picker with fuzzy search, directory drill-down (ArrowRight in, ArrowLeft up) and the highlighted file previewed in the picker's window.

**`LOAD_MESSAGES`** · `src/frontend/features/editor/FilePanel.tsx:444-449` · constant · ×1 files · ×2 uses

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

**`LazyCanvasWorkspace`** · `src/frontend/features/editor/canvas/LazyCanvas.ts:10-13` · constant · ×1 files · ×1 uses

```ts
export const LazyCanvasWorkspace
```

Own module, like LazyAnnotatedPdfViewer: a static import would pull the canvas editor (ink, camera, attachments, mutation sync) into every importer's bundle.

**`LazyDiffViewer`** · `src/frontend/features/editor/diff/LazyDiffViewer.ts:7-10` · constant · ×1 files · ×1 uses

```ts
export const LazyDiffViewer
```

Own module, like LazyAnnotatedPdfViewer: a static import would put the diff and review surfaces in the start page's bundle.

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

**`NeovimCommand`** · `src/frontend/features/editor/neovimProtocol.ts:4-18` · type · ×1 files · ×1 uses

```ts
export type NeovimCommand
```

What the app asks of a running session.

**`NeovimSelection`** · `src/frontend/features/editor/NeovimEditor.tsx:47` · type · ×1 files · ×1 uses

```tsx
export type NeovimSelection
```

Lines picked in visual mode with the ask keymap, 1-based and inclusive, `text` is those full lines of the file at `path`.

**`NeovimStopped`** · `src/frontend/features/editor/NeovimEditor.tsx:326-335` · function · ×1 files · ×1 uses

```tsx
export function NeovimStopped({ message, action, onAction }: { message?: string; action: string; onAction: () => void })
```

Neovim's stopped page: an optional `message` over one button, filling its positioned parent.

**`RawFileView`** · `src/frontend/features/editor/RawFileView.tsx:12-22` · function · ×1 files · ×1 uses

```tsx
export function RawFileView({ path, kind }: { path: string; kind: "image" | "pdf" })
```

Image and PDF render from the raw file URL, the way the file finder previews them.

**`ReviewActions`** · `src/frontend/features/editor/diff/useReviewSession.ts:19-24` · type · ×1 files · ×4 uses

```ts
export type ReviewActions
```

**`ReviewNote`** · `src/frontend/features/editor/diff/review.ts:24-27` · interface · ×1 files · ×4 uses

```ts
export interface ReviewNote extends NoteAnchor
```

**`ShellTerminals`** · `src/frontend/features/editor/ShellTerminal.tsx:231-273` · function · ×1 files · ×1 uses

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

**`anchorAt`** · `src/frontend/features/editor/diff/review.ts:34-45` · function · ×1 files · ×1 uses

```ts
export function anchorAt(path: string, lines: PatchLine[], index: number, side: ReviewSide): NoteAnchor | null
```

Anchor at `lines[index]`, quoting neighbours within the same hunk.

**`followFileLink`** · `src/frontend/features/editor/useEditorView.ts:27-32` · function · ×1 files · ×1 uses

```ts
export function followFileLink(event: MouseEvent, onNavigate: ((path: string) => void) | undefined): void
```

A click on a rendered `#file:<path>` link hands `<path>` to `onNavigate` instead of changing the URL hash.

**`isToolArtifact`** · `src/frontend/features/editor/useEditorView.ts:19-21` · function · ×1 files · ×1 uses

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

**`usePreviewEdits`** · `src/frontend/features/editor/usePreviewEdits.ts:39-81` · function · ×1 files · ×1 uses

```ts
export function usePreviewEdits({ text, write, refresh, report }: PreviewEditsOptions)
```

The text a preview shows and its `edit` handler. Pass stable callbacks: `edit` changes with them, and the preview renders again.

- Writes run one at a time, overlapping ones could leave the older text on disk
- An edit made on top of one that failed carries both, so it is written over the text the failed one was made from
- After the last write the preview shows the file's text again. While `text` did not follow, it keeps showing what was stored
- When the last write failed, the preview goes back to the file's text at once

**`useRevealPanelTab`** · `src/frontend/features/editor/FilePanel.tsx:113-115` · function · ×1 files · ×1 uses

```tsx
export function useRevealPanelTab(): (id: string) => void
```

Show a pinned tab of this tab's file panel by its id, expanding the panel; one not pinned yet shows once it is.

**`useWorkbenchEditor`** · `src/frontend/features/editor/useWorkbenchEditor.ts:70-255` · function · ×1 files · ×1 uses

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
- Every change of an open file from outside Neovim (the agent, a terminal, another device) is read and, when it differs from its synced text, becomes that text and is pushed into Neovim, the backend merges it into unsaved edits
- Without a running session the change still becomes the synced text, which the rendered pane shows and a restart opens
- A file closed or renamed while it was read is not pushed
- A failed read is left to the file's next change
