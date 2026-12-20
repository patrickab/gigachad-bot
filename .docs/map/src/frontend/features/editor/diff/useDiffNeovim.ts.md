# `src/frontend/features/editor/diff/useDiffNeovim.ts`

Opens one changed file of a root in Neovim against HEAD, from the diff view.

## Directory

- [`src/frontend/features/editor/diff/`](../diff.md)

## Imports

- [`src/frontend/features/editor/NeovimEditor.tsx`](../NeovimEditor.tsx.md)
- [`src/frontend/hooks/useFollowFiles.ts`](../../../hooks/useFollowFiles.ts.md)
- [`src/frontend/lib/client/index.ts`](../../../lib/client/index.ts.md)
- [`src/frontend/lib/paths.ts`](../../../lib/paths.ts.md)
- [`src/frontend/lib/utils.ts`](../../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/editor/diff/DiffViewer.tsx`](DiffViewer.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useDiffNeovim`](#interface-useDiffNeovim) | function | ×1 | ×1 | Edit one changed file of `root` in Neovim against HEAD; `onReturn` runs when the editor closes. | `src/frontend/features/editor/diff/useDiffNeovim.ts:10-53` |

<a id="interface-useDiffNeovim"></a>

**`useDiffNeovim`** · `src/frontend/features/editor/diff/useDiffNeovim.ts:10-53` · function · ×1 files · ×1 uses

```ts
export function useDiffNeovim(root: string, onReturn: () => void)
```

Edit one changed file of `root` in Neovim against HEAD; `onReturn` runs when the editor closes.
