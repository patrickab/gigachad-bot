# `src/frontend/features/notebook/syntaxHighlight.ts`

Colors code in notebook cells after the user's Neovim scheme, beyond what JupyterLab's highlighter can tell apart.

Consumes:
- The `--nb-syn-*` palette and the `gc-syn-*` class styles in `notebook-theme.css`
- Node names of Lezer's Python grammar (CodeMirror's parser)

Provides:
- An editor extension list for the notebook component

Invariants:
- The exported array keeps its identity: the library rebuilds its editor features when it changes
- The extension name is unique in the registry, a duplicate throws
- The styles have high precedence, because JupyterLab's own highlighter is applied as well

Facts:
- `self`, `cls` and decorator names have no highlight tag of their own in the grammar, so they are marked with CSS classes from the syntax tree
- Marks cover only the visible ranges and are rebuilt when the document, the viewport or the syntax tree changes

## Directory

- [`src/frontend/features/notebook/`](../notebook.md)

## Imported by

- [`src/frontend/features/notebook/NotebookEditor.tsx`](NotebookEditor.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NOTEBOOK_EDITOR_EXTENSIONS`](#interface-NOTEBOOK_EDITOR_EXTENSIONS) | constant | ×1 | ×1 | Stable reference: the library rebuilds its editor features when the array identity changes. Name unique across the… | `src/frontend/features/notebook/syntaxHighlight.ts:63-68` |

<a id="interface-NOTEBOOK_EDITOR_EXTENSIONS"></a>

**`NOTEBOOK_EDITOR_EXTENSIONS`** · `src/frontend/features/notebook/syntaxHighlight.ts:63-68` · constant · ×1 files · ×1 uses

```ts
export const NOTEBOOK_EDITOR_EXTENSIONS: IEditorExtensionFactory[]
```

Stable reference: the library rebuilds its editor features when the array identity changes. Name unique across the registry (a duplicate throws).
