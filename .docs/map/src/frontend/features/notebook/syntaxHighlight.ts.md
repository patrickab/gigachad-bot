# `src/frontend/features/notebook/syntaxHighlight.ts`

?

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
