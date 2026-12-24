# `src/frontend/features/workbench/NotebookWorkbench.tsx`

The workbench for a Jupyter notebook: the notebook view, optional Neovim editing of its cells, and the agent chat.

With Neovim on, the notebook is also open as plain text with cell markers (percent text). Changes go both ways, and the notebook always stays the source of truth.

Consumes:
- The notebook's text form, kept in step with the open notebook
- The shared workbench frame, chat drawer and view choice

Provides:
- Saving in Neovim applies the text to the notebook, and a run request from Neovim runs the cell at that line
- Lines selected in Neovim can be quoted into the chat

Invariants:
- The text buffer never exists on disk; its path is only the notebook's path plus the language's extension
- Each session has its own text store, so another notebook opened in the same tab never starts on the previous one's text

State:
- Whether Neovim was quit is remembered per session; reopening starts a fresh buffer from the notebook as it is then

Facts:
- The render that renews the text store must not open a session yet, since it still reads the old store
- Notebook changes are followed even while Neovim is closed, so a new session starts on current text

## Directory

- [`src/frontend/features/workbench/`](../workbench.md)

## Imports

- [`src/frontend/contexts/SettingsContext.tsx`](../../contexts/SettingsContext.tsx.md)
- [`src/frontend/contexts/tabWorkingDirectory.ts`](../../contexts/tabWorkingDirectory.ts.md)
- [`src/frontend/features/editor/NeovimEditor.tsx`](../editor/NeovimEditor.tsx.md)
- [`src/frontend/features/notebook/NotebookDocument.tsx`](../notebook/NotebookDocument.tsx.md)
- [`src/frontend/features/notebook/notebookTextStore.ts`](../notebook/notebookTextStore.ts.md)
- [`src/frontend/features/workbench/WorkbenchChat.tsx`](WorkbenchChat.tsx.md)
- [`src/frontend/features/workbench/WorkbenchFrame.tsx`](WorkbenchFrame.tsx.md)
- [`src/frontend/features/workbench/WorkbenchSplit.tsx`](WorkbenchSplit.tsx.md)
- [`src/frontend/features/workbench/pages.ts`](pages.ts.md)
- [`src/frontend/features/workbench/quote.ts`](quote.ts.md)
- [`src/frontend/lib/paths.ts`](../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)
- [`src/frontend/lib/workbenchLead.ts`](../../lib/workbenchLead.ts.md)

## Imported by

- [`src/frontend/features/workbench/LazyWorkbench.ts`](LazyWorkbench.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NotebookWorkbench`](#interface-NotebookWorkbench) | function | ×0 | ×0 | A notebook (`.ipynb`) shown by the tab `tabId`, with the workbench's Pi chat drawer. | `src/frontend/features/workbench/NotebookWorkbench.tsx:37-97` |

<a id="interface-NotebookWorkbench"></a>

**`NotebookWorkbench`** · `src/frontend/features/workbench/NotebookWorkbench.tsx:37-97` · function · ×0 files · ×0 uses

```tsx
export function NotebookWorkbench({ path, tabId, ...chatProps }: NotebookWorkbenchProps)
```

A notebook (`.ipynb`) shown by the tab `tabId`, with the workbench's Pi chat drawer.

- With Neovim on, a buffer holds the notebook as percent text (`<notebook>.ipynb<ext>`, never on disk). The notebook stays the source of truth: `:w` applies the text, every change of the notebook reaches the buffer
- `:q` leaves a "Start Neovim" button that opens a fresh buffer of the notebook as it is then
- The chat runs where the notebook's kernel runs (the mount root holding it, else its folder, picked by the backend), so relative links resolve there
- Visual-mode `<leader>a` quotes the selected lines into the chat draft
