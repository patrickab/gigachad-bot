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
| [`FileMountPicker`](#interface-FileMountPicker) | function | ×1 | ×1 | Dialog that completes a typed path from the folders on the backend's disk. A typed git link goes to `onClone`, anything… | `src/frontend/features/navigation/FileMountPicker.tsx:40-185` |
| [`splitPath`](#interface-splitPath) | function | ×0 | ×0 | `~/git/gi` as the directory `~/git/` and the fragment `gi`. | `src/frontend/features/navigation/FileMountPicker.tsx:26-31` |

<a id="interface-FileMountPicker"></a>

**`FileMountPicker`** · `src/frontend/features/navigation/FileMountPicker.tsx:40-185` · function · ×1 files · ×1 uses

```tsx
export function FileMountPicker({ open, onClose, onConfirm, onClone }: {
  open: boolean
  onClose: () => void
  onConfirm: (path: string) => Promise<void>
  onClone: (url: string) => Promise<void>
})
```

Dialog that completes a typed path from the folders on the backend's disk. A typed git link goes to `onClone`, anything else to `onConfirm`.

<a id="interface-splitPath"></a>

**`splitPath`** · `src/frontend/features/navigation/FileMountPicker.tsx:26-31` · function · ×0 files · ×0 uses

```tsx
export function splitPath(text: string): { dir: string; fragment: string }
```

`~/git/gi` as the directory `~/git/` and the fragment `gi`.
