# `packages/memory-store/ts/repo_map/visualize/client/palette.ts`

The explorer's search overlay (Ctrl+K): finds files and directories as you type and selects the chosen one.

It opens by shortcut or from the sidebar's search button while a repository is shown. Search covers paths, summaries and page text; until the page text has loaded, or if that fails, it searches paths and summaries and says so.

Consumes:
- The explorer store's events: a search request opens it, a repository change closes it, a new graph makes its index outdated
- The search index of the repository, from the server or the static copy
- Ranking and row HTML from palette-lib.ts

Provides:
- Selection of the chosen node through the store
- Ctrl+K for the whole page, also from text fields

Invariants:
- While open it consumes Esc with preventDefault, so client.ts does not also clear the selection
- An index load from before the last graph or repository change is dropped
- The closed region is both hidden and inert

State:
- Module-level variables hold the open flag, results, active row and index: one palette per page
- The query text stays in the field between openings

Facts:
- The index loads at the first opening per graph, or at once when a graph arrives while the palette is open, not with the page
- A failed index load is not retried until the next graph or repository change
- A graph reload while open rebuilds the results and puts the active row back to the first
- The pointer makes a row active only when its position differs from the last one seen over the list, so scrolling by keyboard under a resting pointer does not change it

## Directory

- [`packages/memory-store/ts/repo_map/visualize/client/`](../client.md)

## Imports

- [`packages/memory-store/ts/repo_map/visualize/client-lib.ts`](../client-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/app.ts`](app.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/data.ts`](data.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/types.ts`](../types.ts.md)
- [`src/frontend/lib/repo-map/dom.ts`](../../../../../../src/frontend/lib/repo-map/dom.ts.md)
- [`src/frontend/lib/repo-map/palette-lib.ts`](../../../../../../src/frontend/lib/repo-map/palette-lib.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/visualize/client.ts`](../client.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`mountPalette`](#interface-mountPalette) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/palette.ts:35-42` |

<a id="interface-mountPalette"></a>

**`mountPalette`** · `packages/memory-store/ts/repo_map/visualize/client/palette.ts:35-42` · function · ×1 files · ×1 uses

```ts
export function mountPalette(paletteRegion: HTMLElement, explorerApp: ExplorerApp): void
```
