# `src/frontend/features/editor/TextDocumentEditor.tsx`

Editor for text documents with edit and rendered preview, in Neovim or in the browser's code editor.

Opens Markdown, LaTeX and tool artifacts such as plots and diagrams, loads and saves their text and switches between source and rendering. The architecture source editor is the same editor with another save target: the backend refuses architecture text that no longer parses.

Consumes:
- The shared file document hook, which loads, saves and follows the file on disk, here taking a new path as a rename
- The shared write of a text reference, which picks the disk file or the stored document from the path
- The shared handling of preview edits, used while Neovim is on
- The Neovim setting, which picks the editor once the text is saved
- The backend's rendered copy of a Markdown file, in which wiki links and images are resolved

Provides:
- Saves an absolute path in place on disk and any other path as a stored document under its own key, also when another project lists it, unless the caller overrides the write
- A renamed document keeps its text, unsaved edits and Neovim session, and later saves go to the new path
- Changes on disk are merged into Neovim's unsaved edits
- A saved architecture source updates the model every window of the project shows
- After a save, or a change on disk while the browser editor has no unsaved edits, the preview shows the new text; the previous rendered copy stays until the new one arrives
- In the browser editor a save is merged with changes made elsewhere since, and the merged text shown; one that cannot be merged is refused with a message, and a further save replaces the stored text
- Saves the text before the document moves, before Escape closes it and before a changed Neovim setting swaps the editor; on failure it says why and the document stays

Invariants:
- A host showing another file must mount a fresh editor (keyed): a new path alone is treated as the same document renamed
- While Neovim runs it holds the text, so changes from elsewhere must also be sent to its buffer
- The Neovim session belongs to the editor's hook, not to the terminal view: switching to the preview keeps unsaved edits, unmounting this editor loses them
- The Neovim session key is the path of the first mount: another key would end the session
- The rendered copy is requested only while the preview shows a .md or .markdown file with wiki links or images: resolving them can take over a minute

Facts:
- A save made to leave the document never writes a file that is gone anew; with the browser editor the message then asks for Ctrl+S twice, as the first save the user asks for is refused too, and with Neovim the session's refusal asks for `:w` twice
- Leaving with the browser editor also fails when text was typed while the save ran
- Escape closes only if the save succeeded and the editor is still mounted on the same path
- Only the refusal of a file on disk says that saving again replaces it, so the editor adds that sentence for stored documents and architecture sources
- The rendered copy is made from the stored file, so unsaved edits are missing in a preview that shows it
- The rendered copy is read again per save or followed change, not per edited text: a save leaves the edited text unchanged yet outdates the copy
- The preview renders every text but a plot as Markdown, LaTeX, architecture source, shell scripts and JSON included, but only real Markdown files get links resolved
- The preview is editable only for a text that is neither `.tex` nor `.c4` and has no wiki links or images, because otherwise the shown text is not the source
- With Neovim on, an edit in the preview is written to the file at once; made in or beside Neovim's unsaved edits, or on a file that is gone, it also goes to the buffer as `edit_content` and stays unsaved there, also when the file refused the write
- With Neovim on, Neovim's own saves are written over the base its session names, not over the text the editor last read
- A missing document opens blank, while a failed or binary load shows an error and leaves the stored content alone
- Architecture saves are read back, since the server prunes uses of removed elements; text typed during that read stays
- The save shortcut works only in the active tab and with Neovim off
- A notice, and on a device without hover the artifact switch, takes a row of its own above the text, so that it covers none

## Directory

- [`src/frontend/features/editor/`](../editor.md)

## Imports

- [`src/frontend/components/content/LaTeXMarkdown.tsx`](../../components/content/LaTeXMarkdown.tsx.md)
- [`src/frontend/components/content/PlotElement.tsx`](../../components/content/PlotElement.tsx.md)
- [`src/frontend/components/diagram/PictureHost.tsx`](../../components/diagram/PictureHost.tsx.md)
- [`src/frontend/components/ui/DocumentLoadState.tsx`](../../components/ui/DocumentLoadState.tsx.md)
- [`src/frontend/components/ui/top-bar/TopBarFit.tsx`](../../components/ui/top-bar/TopBarFit.tsx.md)
- [`src/frontend/contexts/KeyScope.tsx`](../../contexts/KeyScope.tsx.md)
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
- [`src/frontend/hooks/useFileOpening.ts`](../../hooks/useFileOpening.ts.md)
- [`src/frontend/hooks/useLoaded.ts`](../../hooks/useLoaded.ts.md)
- [`src/frontend/hooks/useResetOnChange.ts`](../../hooks/useResetOnChange.ts.md)
- [`src/frontend/hooks/useRootFileDocument.ts`](../../hooks/useRootFileDocument.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/architecturePaths.ts`](../../lib/domain/architecturePaths.ts.md)
- [`src/frontend/lib/domain/fileContent.ts`](../../lib/domain/fileContent.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/DocumentEditor.tsx`](DocumentEditor.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureWindow.tsx`](architecture/ArchitectureWindow.tsx.md)
- [`src/frontend/features/editor/canvas/CanvasDocumentEditor.tsx`](canvas/CanvasDocumentEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DocumentEditorProps`](#interface-DocumentEditorProps) | interface | ×2 | ×3 |  | `src/frontend/features/editor/TextDocumentEditor.tsx:35-45` |
| [`TextDocumentEditor`](#interface-TextDocumentEditor) | function | ×2 | ×2 | Edit the text document at `path`. | `src/frontend/features/editor/TextDocumentEditor.tsx:83-259` |
| [`ArchitectureSourceEditor`](#interface-ArchitectureSourceEditor) | function | ×1 | ×1 | Edit a project's `.c4` source as text. Text that no longer parses into a model is not saved, a save reaches every open… | `src/frontend/features/editor/TextDocumentEditor.tsx:70-73` |

<a id="interface-DocumentEditorProps"></a>

**`DocumentEditorProps`** · `src/frontend/features/editor/TextDocumentEditor.tsx:35-45` · interface · ×2 files · ×3 uses

```tsx
export interface DocumentEditorProps
```

<a id="interface-TextDocumentEditor"></a>

**`TextDocumentEditor`** · `src/frontend/features/editor/TextDocumentEditor.tsx:83-259` · function · ×2 files · ×2 uses

```tsx
export function TextDocumentEditor({ path, onClose, persistOverride, onNavigate, model, isFramed = false }: DocumentEditorProps)
```

Edit the text document at `path`.

- A save is merged with what others wrote since the text was read. When both changed the same lines it is refused with a message, saving again replaces the stored text
- A change on disk reaches a clean editor and is merged into Neovim's unsaved edits. Unsaved text in the plain editor stays as it is
- A stored document is saved under its own key, also when another project lists it. `persistOverride` replaces that write
- Another `path` is the same document renamed: its text and Neovim session stay, and later saves go there

<a id="interface-ArchitectureSourceEditor"></a>

**`ArchitectureSourceEditor`** · `src/frontend/features/editor/TextDocumentEditor.tsx:70-73` · function · ×1 files · ×1 uses

```tsx
export function ArchitectureSourceEditor(props: DocumentEditorProps)
```

Edit a project's `.c4` source as text. Text that no longer parses into a model is not saved, a save reaches every open window of the project.
