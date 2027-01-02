# `src/frontend/features/editor/RootFileView.tsx`

Shows a file from disk in the tab's side panel by its type, and offers a read-only preview of any file.

What the side panel renders for an opened file: images and PDFs as themselves, notebooks in the notebook editor, canvases and `.plot.json` files in their document editor, Markdown as an editable page, other text in Neovim or, with Neovim off, rendered read-only. The preview is a separate way to look at a file without editing, for callers that place it themselves.

Consumes:
- Absolute paths inside the folders the backend may read
- The Neovim setting and the tab's working directory, against which the panel's label is shortened
- The shared decision of what a text file's content is, for read-only views
- The page's performance records, for the running `open_file` interaction
- The save of open document editors, before a drawn document, Markdown or text file closes or a Markdown or text file moves to the workbench

Provides:
- Text files opened later under the same mount become buffers of the running Neovim session
- Closing a text panel first saves every file of its Neovim session and keeps the panel open with a notice if that fails
- A drawn document, Markdown or text file closes only once saved, as does a Markdown or text file moving to the workbench
- A changed Neovim setting switches a text view only once its text is saved
- The preview follows the file on disk and refuses every write
- The preview's optional `onShown`, called once content shows or the file could not be read
- Ends or cancels `open_file` for read-only text; with Neovim on the terminal ends it
- A `center` top bar slot in the panel's header, where a notebook opened here puts its controls

Invariants:
- A notebook opens only inside a tab, else it throws
- The notebook view has a top bar slot scope of its own around the panel, so its controls never reach the tab's top bar
- `onShown` of the preview must be stable or harmless to repeat: it sits in an effect's dependencies

Facts:
- Its importers load it on demand: a static import would put the Neovim and notebook code it pulls in into the start page
- A renamed file reaches it as a new `path` from its caller; the file panel follows renames
- A drawn document has a key scope of its own, so Escape and shortcuts pressed in the chat leave the file alone
- A requested line applies to the Markdown page and to Neovim; Neovim's editor session holds it until it can show it, and read-only text ignores it
- Only the preview shows HTML files as an isolated page
- Read-only text draws a plot figure and, in the preview, shows a readable notebook as its cells and outputs, with their data images
- Other non-Markdown text is rendered as a code block highlighted by its extension, a plot file without a figure included

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/components/content/HtmlFrame.tsx`](../../components/content/HtmlFrame.tsx.md)
- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/PlotElement.tsx`](../../components/content/PlotElement.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
- [`src/frontend/components/ui/snap-view/defineSnapView.ts`](../../components/ui/snap-view/defineSnapView.ts.md)
- [`src/frontend/components/ui/top-bar/TopBarSlots.tsx`](../../components/ui/top-bar/TopBarSlots.tsx.md)
- [`src/frontend/contexts/KeyScope.tsx`](../../contexts/KeyScope.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/contexts/tabWorkingDirectory.ts`](../../contexts/tabWorkingDirectory.ts.md)
- [`src/frontend/features/editor/FilePanel.tsx`](FilePanel.tsx.md)
- [`src/frontend/features/editor/LazyDocumentEditor.ts`](LazyDocumentEditor.ts.md)
- [`src/frontend/features/editor/MarkdownEditor.tsx`](MarkdownEditor.tsx.md)
- [`src/frontend/features/editor/NeovimEditor.tsx`](NeovimEditor.tsx.md)
- [`src/frontend/features/editor/RawFileView.tsx`](RawFileView.tsx.md)
- [`src/frontend/features/editor/openDocuments.ts`](openDocuments.ts.md)
- [`src/frontend/features/editor/snapViews.tsx`](snapViews.tsx.md)
- [`src/frontend/features/editor/useWorkbenchEditor.ts`](useWorkbenchEditor.ts.md)
- [`src/frontend/features/notebook/NotebookDocument.tsx`](../notebook/NotebookDocument.tsx.md)
- [`src/frontend/features/notebook/notebookTextStore.ts`](../notebook/notebookTextStore.ts.md)
- [`src/frontend/hooks/useEditorPath.ts`](../../hooks/useEditorPath.ts.md)
- [`src/frontend/hooks/useFileOpening.ts`](../../hooks/useFileOpening.ts.md)
- [`src/frontend/hooks/useRootFileDocument.ts`](../../hooks/useRootFileDocument.ts.md)
- [`src/frontend/lib/domain/fileContent.ts`](../../lib/domain/fileContent.ts.md)
- [`src/frontend/lib/domain/workbench.ts`](../../lib/domain/workbench.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)
- [`src/frontend/packages/chat-ui/src/index.ts`](../../packages/chat-ui/src/index.ts.md)

## Imported by

- [`src/frontend/features/editor/FilePanel.tsx`](FilePanel.tsx.md)
- [`src/frontend/features/editor/snapViews.tsx`](snapViews.tsx.md)
- [`src/frontend/features/mobile/files/FileReader.tsx`](../mobile/files/FileReader.tsx.md)
- [`src/frontend/features/pi/ThreadWidgets.tsx`](../pi/ThreadWidgets.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FilePreview`](#interface-FilePreview) | function | ×0 | ×0 | A read-only look at the file at `path`, following its changes. `onShown` is called once the content shows, or the file… | `src/frontend/features/editor/RootFileView.tsx:75-78` |
| [`RootFileView`](#interface-RootFileView) | function | ×0 | ×0 | Show the file at `path` (absolute, inside a file root). Canvases and plots open in their document editor, Markdown as a… | `src/frontend/features/editor/RootFileView.tsx:55-66` |
| [`RootFileViewProps`](#interface-RootFileViewProps) | interface | ×0 | ×0 |  | `src/frontend/features/editor/RootFileView.tsx:46-52` |

<a id="interface-FilePreview"></a>

**`FilePreview`** · `src/frontend/features/editor/RootFileView.tsx:75-78` · function · ×0 files · ×0 uses

```tsx
export function FilePreview({ path, title, onShown }: { path: string; title: string; onShown?: () => void })
```

A read-only look at the file at `path`, following its changes. `onShown` is called once the content shows, or the file could not be read.

<a id="interface-RootFileView"></a>

**`RootFileView`** · `src/frontend/features/editor/RootFileView.tsx:55-66` · function · ×0 files · ×0 uses

```tsx
export function RootFileView(props: RootFileViewProps): ReactElement
```

Show the file at `path` (absolute, inside a file root). Canvases and plots open in their document editor, Markdown as a page to edit, other text in Neovim, or read-only where Neovim is off.

<a id="interface-RootFileViewProps"></a>

**`RootFileViewProps`** · `src/frontend/features/editor/RootFileView.tsx:46-52` · interface · ×0 files · ×0 uses

```tsx
export interface RootFileViewProps
```
