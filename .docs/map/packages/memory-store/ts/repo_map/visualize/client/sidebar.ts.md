# `packages/memory-store/ts/repo_map/visualize/client/sidebar.ts`

The explorer's left sidebar: repository switcher, search button and the repository's file tree.

It is the list-style way through a repository beside the canvas picture. Choosing a row selects that file or directory for the whole page, and a selection made elsewhere is opened and scrolled to in the tree.

Consumes:
- The explorer store's state and events; folding, the keyboard cursor and the switcher menu follow user input directly, without the store
- Tree model and visible rows from sidebar-lib.ts

Provides:
- Selection from the tree by click or Enter, and keyboard movement by arrows, Home and End
- Switching repositories, and the request that opens the search overlay

Invariants:
- Only rows of open directories exist in the DOM
- A key with a modifier is left alone, so Alt+Left/Right stays history navigation
- While the focus is inside the switcher, its open menu consumes Esc, so client.ts does not also clear the selection

State:
- Module-level variables hold the tree, open directories, rows and keyboard cursor: one sidebar per page, nothing persists

Facts:
- The tree is one focusable element with a cursor row; the cursor is separate from the selection
- A graph reload keeps open directories and scroll position; a first load opens only the root and the selection's ancestors
- The fold control only folds; a click elsewhere on a directory row selects it without opening it
- When the repository list lacks the open repository, the switcher lists that one itself
- Unavailable repositories are listed but cannot be chosen

## Directory

- [`packages/memory-store/ts/repo_map/visualize/client/`](../client.md)

## Imports

- [`packages/memory-store/ts/repo_map/index.ts`](../../index.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/app.ts`](app.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/types.ts`](../types.ts.md)
- [`src/frontend/lib/repo-map/dom.ts`](../../../../../../src/frontend/lib/repo-map/dom.ts.md)
- [`src/frontend/lib/repo-map/nodes.ts`](../../../../../../src/frontend/lib/repo-map/nodes.ts.md)
- [`src/frontend/lib/repo-map/sidebar-lib.ts`](../../../../../../src/frontend/lib/repo-map/sidebar-lib.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/visualize/client.ts`](../client.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`mountSidebar`](#interface-mountSidebar) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/sidebar.ts:33-50` |

<a id="interface-mountSidebar"></a>

**`mountSidebar`** · `packages/memory-store/ts/repo_map/visualize/client/sidebar.ts:33-50` · function · ×1 files · ×1 uses

```ts
export function mountSidebar(sidebarRegion: HTMLElement, explorerApp: ExplorerApp): void
```
