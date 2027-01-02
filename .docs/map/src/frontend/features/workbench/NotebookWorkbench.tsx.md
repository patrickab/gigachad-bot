# `src/frontend/features/workbench/NotebookWorkbench.tsx`

The workbench for a Jupyter notebook: the notebook view, optional Neovim editing of its cells, and the agent chat.

With Neovim on, the notebook is also open as plain text with cell markers (percent text). Changes go both ways, and the notebook always stays the source of truth.

Consumes:
- The notebook's text form, kept in step with the open notebook
- The shared document frame, chat drawer and view choice
- The Neovim setting and the save-before-leaving rules of `features/editor/openDocuments`

Provides:
- Saving in Neovim applies the text to the notebook, and a run request from Neovim runs the cell at that line
- Lines selected in Neovim can be quoted into the chat
- Unsaved Neovim text is saved before the notebook is taken out of its tab or window; a failed save shows a notice and keeps it there, unless the file is gone
- A changed Neovim setting takes effect only once the unsaved text is stored, or the save finds the file gone

Invariants:
- The text buffer never exists on disk; its path is only the notebook's path plus the language's extension
- Each session has its own text store, so another notebook opened in the same tab never starts on the previous one's text
- A session is keyed by tab and the generation of `useEditorPath`, so a rename keeps it and another notebook starts a new one

State:
- Whether Neovim was quit is remembered per session; reopening starts a fresh buffer from the notebook as it is then

Facts:
- A save that fails because the file is gone lets the notebook be left, as no save can store the text and staying would trap it; the closed notebook's message offers the typed lines
- The render that renews the text store must not open a session yet, since it still reads the old store
- Notebook changes are followed even while Neovim is closed, so a new session starts on current text
- The backend picks the chat's folder to match where the notebook's kernel runs, so relative links resolve there

## Directory

- [`src/frontend/features/workbench/`](../workbench.md)

## Imports

- [`src/frontend/components/ui/pages.ts`](../../components/ui/pages.ts.md)
- [`src/frontend/contexts/tabWorkingDirectory.ts`](../../contexts/tabWorkingDirectory.ts.md)
- [`src/frontend/features/editor/NeovimEditor.tsx`](../editor/NeovimEditor.tsx.md)
- [`src/frontend/features/editor/openDocuments.ts`](../editor/openDocuments.ts.md)
- [`src/frontend/features/notebook/NotebookDocument.tsx`](../notebook/NotebookDocument.tsx.md)
- [`src/frontend/features/notebook/notebookTextStore.ts`](../notebook/notebookTextStore.ts.md)
- [`src/frontend/features/workbench/DocumentFrame.tsx`](DocumentFrame.tsx.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](WorkbenchChat.tsx.md)
- [`src/frontend/features/workbench/WorkbenchNotes.tsx`](WorkbenchNotes.tsx.md)
- [`src/frontend/features/workbench/quote.ts`](quote.ts.md)
- [`src/frontend/features/workbench/useWorkbenchNotice.ts`](useWorkbenchNotice.ts.md)
- [`src/frontend/hooks/useEditorPath.ts`](../../hooks/useEditorPath.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)
- [`src/frontend/lib/workbenchLead.ts`](../../lib/workbenchLead.ts.md)

## Imported by

- [`src/frontend/features/workbench/LazyWorkbench.ts`](LazyWorkbench.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NotebookWorkbench`](#interface-NotebookWorkbench) | function | ×0 | ×0 | The notebook stays the source of truth: Neovim's buffer of its percent text is never on disk, `:w` applies it. `:q`… | `src/frontend/features/workbench/NotebookWorkbench.tsx:34-114` |

<a id="interface-NotebookWorkbench"></a>

**`NotebookWorkbench`** · `src/frontend/features/workbench/NotebookWorkbench.tsx:34-114` · function · ×0 files · ×0 uses

```tsx
export function NotebookWorkbench({ path, tabId, ...chatProps }: NotebookWorkbenchProps)
```

The notebook stays the source of truth: Neovim's buffer of its percent text is never on disk, `:w` applies it.
`:q` shows the cells and leaves a button in the editor that opens a fresh buffer.
