# `src/frontend/features/navigation/FileMountPicker.tsx`

Picker that mounts a folder or clones a git link as a file root, with path completion.

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/components/ui/Dialog.tsx`](../../components/ui/Dialog.tsx.md)
- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/hooks/useAsyncAction.ts`](../../hooks/useAsyncAction.ts.md)
- [`src/frontend/hooks/useResetOnChange.ts`](../../hooks/useResetOnChange.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/files.ts`](../../lib/domain/files.ts.md)
- [`src/frontend/lib/fuzzy.ts`](../../lib/fuzzy.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/navigation/Sidebar.tsx`](Sidebar.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileMountPicker`](#interface-FileMountPicker) | function | ×1 | ×1 | Pick a backend directory to add as file mount. | `src/frontend/features/navigation/FileMountPicker.tsx:46-202` |
| [`splitPath`](#interface-splitPath) | function | ×0 | ×0 | The directory a typed path lists and the fragment after its last `/` that filters it: `~/git/gi` is `~/git/` and `gi`. | `src/frontend/features/navigation/FileMountPicker.tsx:25-30` |

<a id="interface-FileMountPicker"></a>

**`FileMountPicker`** · `src/frontend/features/navigation/FileMountPicker.tsx:46-202` · function · ×1 files · ×1 uses

```tsx
export function FileMountPicker({ open, onClose, onConfirm, onClone }: {
  open: boolean
  onClose: () => void
  onConfirm: (path: string) => Promise<void>
  onClone: (url: string) => Promise<void>
})
```

Pick a backend directory to add as file mount.

- Starts at the backend user's home, the list shows the folders of the typed path's last directory, fuzzy filtered by what follows its last `/`
- Up/Down move the highlight, Tab completes it into the path and lists its folders, Enter completes it too while the typed fragment is no folder yet
- Clicking a directory opens it, the up button opens its parent
- Enter or "Add" adds the typed path
- A pasted https or ssh git link is cloned instead, "Clone" replaces "Add"

<a id="interface-splitPath"></a>

**`splitPath`** · `src/frontend/features/navigation/FileMountPicker.tsx:25-30` · function · ×0 files · ×0 uses

```tsx
export function splitPath(text: string): { dir: string; fragment: string }
```

The directory a typed path lists and the fragment after its last `/` that filters it: `~/git/gi` is `~/git/` and `gi`.
