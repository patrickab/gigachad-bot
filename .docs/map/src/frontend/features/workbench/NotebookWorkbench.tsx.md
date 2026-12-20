# `src/frontend/features/workbench/NotebookWorkbench.tsx`

A notebook (`.ipynb`) in the workbench: the notebook view, optionally a Neovim buffer of its percent text, and the Pi…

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
