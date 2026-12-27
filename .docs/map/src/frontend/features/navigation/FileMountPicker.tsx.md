# `src/frontend/features/navigation/FileMountPicker.tsx`

Dialog for adding a folder of the backend's machine to the sidebar, by browsing to it or cloning a git link.

A file mount is a folder on the backend's disk that the sidebar shows as a file tree. The dialog browses the backend's directories with path completion; the sidebar performs the mount or clone it asks for.

Consumes:
- The backend's directory listing: resolved path, parent and subdirectory names
- Mount and clone callbacks that reject with the reason to show

Provides:
- The typed path without trailing slashes, or a pasted https or ssh git link, to the matching callback; it closes only after success

Invariants:
- Only the latest directory request applies its result; typing a git link also discards the pending one
- Every opening starts again at the backend user's home

Facts:
- Typing within one directory only filters the loaded list; a new request goes out when the part up to the last `/` changes
- Enter completes the highlighted folder instead of submitting while the typed fragment names no listed folder
- The link check only recognises the shape of a git link, the backend decides whether it is valid
- Listings requested by typing keep the user's spelling, opening a directory replaces it with the resolved path

## Directory

- [`src/frontend/features/navigation/`](../navigation.md)

## Imports

- [`src/frontend/components/ui/ErrorText.tsx`](../../components/ui/ErrorText.tsx.md)
- [`src/frontend/components/ui/FloatingWindow.tsx`](../../components/ui/FloatingWindow.tsx.md)
- [`src/frontend/components/ui/IconButton.tsx`](../../components/ui/IconButton.tsx.md)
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
| [`FileMountPicker`](#interface-FileMountPicker) | function | ×1 | ×1 | Pick a backend directory to add as file mount. | `src/frontend/features/navigation/FileMountPicker.tsx:47-197` |
| [`splitPath`](#interface-splitPath) | function | ×0 | ×0 | The directory a typed path lists and the fragment after its last `/` that filters it: `~/git/gi` is `~/git/` and `gi`. | `src/frontend/features/navigation/FileMountPicker.tsx:26-31` |

<a id="interface-FileMountPicker"></a>

**`FileMountPicker`** · `src/frontend/features/navigation/FileMountPicker.tsx:47-197` · function · ×1 files · ×1 uses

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

**`splitPath`** · `src/frontend/features/navigation/FileMountPicker.tsx:26-31` · function · ×0 files · ×0 uses

```tsx
export function splitPath(text: string): { dir: string; fragment: string }
```

The directory a typed path lists and the fragment after its last `/` that filters it: `~/git/gi` is `~/git/` and `gi`.
