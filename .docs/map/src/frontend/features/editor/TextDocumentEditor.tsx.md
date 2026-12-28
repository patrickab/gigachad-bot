# `src/frontend/features/editor/TextDocumentEditor.tsx`

Editor for text documents with edit and rendered preview, in Neovim or in the browser's code editor.

Opens Markdown, LaTeX and tool artifacts such as plots and diagrams, loads and saves their text and switches between source and rendering. The architecture source editor is the same editor with another save target: the backend refuses architecture text that no longer parses.

Consumes:
- The shared file document hook, which loads, saves and follows the file on disk and answers only the shown path's text
- The shared handling of preview edits, used while Neovim is on
- The Neovim setting, which picks the editor
- The backend's rendered copy of a Markdown file, in which wiki links and images are resolved

Provides:
- Saves an absolute path in place on disk, any other path as a document of the project, unless the caller overrides the write
- Changes on disk are merged into Neovim's unsaved edits
- A saved architecture source updates the model every window of the project shows
- After a save, or a change on disk while the browser editor has no unsaved edits, the preview shows the new text; the previous rendered copy stays until the new one arrives
- In the browser editor a save is merged with changes made elsewhere since, and the merged text shown; one that cannot be merged is refused with a message, and a further save replaces the stored text
- Saves the text before the document moves, and keeps the document where it is when that fails

Invariants:
- Text of another path must never show or save: it relies on the file document hook answering no other path's text, null for a path not read yet
- While Neovim runs it holds the text, so changes from elsewhere must also be sent to its buffer
- The Neovim session belongs to the editor's hook, not to the terminal view: switching to the preview keeps unsaved edits, unmounting this editor loses them
- The rendered copy is requested only while the preview shows a .md or .markdown file with wiki links or images: for a linked name not found beside the file the backend walks whole mounted folders

Facts:
- Only the refusal of a file on disk says that saving again replaces it, so the editor adds that sentence for stored documents and architecture sources
- The rendered copy is made from the file on disk, so unsaved edits are missing in a preview that shows it
- The rendered copy is read again per save or followed change, not per edited text: a save leaves the edited text unchanged yet outdates the copy
- The preview renders every text but a plot as Markdown, LaTeX, architecture source, shell scripts and JSON included, but only real Markdown files get links resolved
- The preview is editable only for a text that is neither `.tex` nor `.c4` and has no wiki links or images, because otherwise the shown text is not the source
- With Neovim on, an edit in the preview is written to disk at once; made in or beside Neovim's unsaved edits it also goes to the buffer as `edit_content` and stays unsaved there, also when the file refused the write
- With Neovim on, Neovim's own saves are written over the base its session names, not over the text the editor last read
- A missing document opens blank, while a failed or binary load shows an error and leaves the stored content alone
- Architecture saves are read back, since the server prunes uses of removed elements; text typed during that read stays
- The save shortcut works only in the active tab and with Neovim off

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/PlotElement.tsx`](../../components/content/PlotElement.tsx.md)
- [`src/frontend/components/diagram/PictureHost.tsx`](../../components/diagram/PictureHost.tsx.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/top-bar/TopBarFit.tsx`](../../components/ui/top-bar/TopBarFit.tsx.md)
- [`src/frontend/contexts/KeyScope.tsx`](../../contexts/KeyScope.tsx.md)
- [`src/frontend/contexts/ProjectContext.tsx`](../../contexts/ProjectContext.tsx.md)
- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/TabContext.tsx`](../../contexts/TabContext.tsx.md)
- [`src/frontend/features/editor/AssistedConsoleEditor.tsx`](AssistedConsoleEditor.tsx.md)
- [`src/frontend/features/editor/EditorShell.tsx`](EditorShell.tsx.md)
- [`src/frontend/features/editor/EditorViewSwitch.tsx`](EditorViewSwitch.tsx.md)
- [`src/frontend/features/editor/NeovimEditor.tsx`](NeovimEditor.tsx.md)
- [`src/frontend/features/editor/openDocuments.ts`](openDocuments.ts.md)
- [`src/frontend/features/editor/useEditorView.ts`](useEditorView.ts.md)
- [`src/frontend/features/editor/usePreviewEdits.ts`](usePreviewEdits.ts.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
- [`src/frontend/hooks/useEscapeLayer.ts`](../../hooks/useEscapeLayer.ts.md)
- [`src/frontend/hooks/useEventListener.ts`](../../hooks/useEventListener.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/hooks/useModeLabel.ts`](../../hooks/useModeLabel.ts.md)
- [`src/frontend/hooks/useResetOnChange.ts`](../../hooks/useResetOnChange.ts.md)
- [`src/frontend/hooks/useRootFileDocument.ts`](../../hooks/useRootFileDocument.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/architecturePaths.ts`](../../lib/domain/architecturePaths.ts.md)
- [`src/frontend/lib/domain/fileContent.ts`](../../lib/domain/fileContent.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/perf/index.ts`](../../lib/perf/index.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/DocumentEditor.tsx`](DocumentEditor.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureWindow.tsx`](architecture/ArchitectureWindow.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasDocumentEditor.tsx`](canvas/CanvasDocumentEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DocumentEditorProps`](#interface-DocumentEditorProps) | interface | ×2 | ×3 |  | `src/frontend/features/editor/TextDocumentEditor.tsx:37-48` |
| [`TextDocumentEditor`](#interface-TextDocumentEditor) | function | ×2 | ×2 | Edit the text document at `path`. | `src/frontend/features/editor/TextDocumentEditor.tsx:85-250` |
| [`ArchitectureSourceEditor`](#interface-ArchitectureSourceEditor) | function | ×1 | ×1 | Edit a project's `.c4` source as text. Text that no longer parses into a model is not saved, a save reaches every open… | `src/frontend/features/editor/TextDocumentEditor.tsx:73-76` |

<a id="interface-DocumentEditorProps"></a>

**`DocumentEditorProps`** · `src/frontend/features/editor/TextDocumentEditor.tsx:37-48` · interface · ×2 files · ×3 uses

```tsx
export interface DocumentEditorProps
```

<a id="interface-TextDocumentEditor"></a>

**`TextDocumentEditor`** · `src/frontend/features/editor/TextDocumentEditor.tsx:85-250` · function · ×2 files · ×2 uses

```tsx
export function TextDocumentEditor({ path, slug, onClose, onSaved, persistOverride, onModeLabel, onNavigate, model, isFramed = false }: DocumentEditorProps)
```

Edit the text document at `path`.

- A save is merged with what others wrote since the text was read. When both changed the same lines it is refused with a message, saving again replaces the stored text
- A change on disk reaches a clean editor and is merged into Neovim's unsaved edits. Unsaved text in the plain editor stays as it is
- `persistOverride` replaces the default write

<a id="interface-ArchitectureSourceEditor"></a>

**`ArchitectureSourceEditor`** · `src/frontend/features/editor/TextDocumentEditor.tsx:73-76` · function · ×1 files · ×1 uses

```tsx
export function ArchitectureSourceEditor(props: DocumentEditorProps)
```

Edit a project's `.c4` source as text. Text that no longer parses into a model is not saved, a save reaches every open window of the project.
