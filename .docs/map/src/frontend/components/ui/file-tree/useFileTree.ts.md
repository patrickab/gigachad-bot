# `src/frontend/components/ui/file-tree/useFileTree.ts`

Remembers which branches of a file tree are open, across tabs and reloads.

Consumes:
- Browser storage under the caller's key; without a key the state lasts as long as the component

Provides:
- One controller interface with two behaviours: id trees, where a branch never toggled is open only if listed in `defaultExpanded`, and path trees that start collapsed
- Mounted trees with the same key share their open branches
- The id tree's controller keeps its identity between renders while its open branches, `defaultExpanded` array and storage key stay the same

Invariants:
- Path tree ids are slash-separated paths: toggling a folder shut closes everything below it by prefix, closing it through `set` leaves what is below open

State:
- Open branches in localStorage: a map of id to open or closed for id trees, a list of open paths for path trees

Facts:
- The id tree's controller is stable only with a stable `defaultExpanded`: an omitted or inline array is new each render and so gives a new controller each render
- The path tree's controller is a new object each render
- The id tree writes from the last render's state, so two separate changes in one event lose the first: pass both to the combined setter
- The path tree applies each change to the current state, so several changes in one event all land
- An older saved format, a plain list of open ids, is still read by the id tree
- Unreadable saved data counts as nothing saved

## Directory

- [`src/frontend/components/ui/file-tree/`](../file-tree.md)

## Imports

- [`src/frontend/hooks/useStoredString.ts`](../../../hooks/useStoredString.ts.md)
- [`src/frontend/lib/storage.ts`](../../../lib/storage.ts.md)

## Imported by

- [`src/frontend/components/ui/file-tree/FileTree.tsx`](FileTree.tsx.md)
- [`src/frontend/features/editor/architecture/ArchitectureTree.tsx`](../../../features/editor/architecture/ArchitectureTree.tsx.md)
- [`src/frontend/features/editor/diff/diffTree.tsx`](../../../features/editor/diff/diffTree.tsx.md)
- [`src/frontend/features/navigation/SidebarBody.tsx`](../../../features/navigation/SidebarBody.tsx.md)
- [`src/frontend/features/pi/repo-map/RepoDocs.tsx`](../../../features/pi/repo-map/RepoDocs.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`useFileTree`](#interface-useFileTree) | function | ×3 | ×3 | Open branches by id. With `storageKey` they are remembered on this device and shared by the trees with that key. | `src/frontend/components/ui/file-tree/useFileTree.ts:26-50` |
| [`usePathTree`](#interface-usePathTree) | function | ×2 | ×2 | Open folders by path: all start collapsed, and collapsing one collapses what lies in it. With `storageKey` they are… | `src/frontend/components/ui/file-tree/useFileTree.ts:62-82` |
| [`FileBranchController`](#interface-FileBranchController) | interface | ×1 | ×3 |  | `src/frontend/components/ui/file-tree/useFileTree.ts:8-14` |

<a id="interface-useFileTree"></a>

**`useFileTree`** · `src/frontend/components/ui/file-tree/useFileTree.ts:26-50` · function · ×3 files · ×3 uses

```ts
export function useFileTree({ storageKey, defaultExpanded = [] }: { storageKey?: string; defaultExpanded?: readonly string[] } = {}): FileBranchController
```

Open branches by id. With `storageKey` they are remembered on this device and shared by the trees with that key.

<a id="interface-usePathTree"></a>

**`usePathTree`** · `src/frontend/components/ui/file-tree/useFileTree.ts:62-82` · function · ×2 files · ×2 uses

```ts
export function usePathTree(storageKey?: string): FileBranchController & { expanded: ReadonlySet<string> }
```

Open folders by path: all start collapsed, and collapsing one collapses what lies in it. With `storageKey` they are remembered on this device.

<a id="interface-FileBranchController"></a>

**`FileBranchController`** · `src/frontend/components/ui/file-tree/useFileTree.ts:8-14` · interface · ×1 files · ×3 uses

```ts
export interface FileBranchController
```
