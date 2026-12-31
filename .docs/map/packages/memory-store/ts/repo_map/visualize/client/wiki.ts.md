# `packages/memory-store/ts/repo_map/visualize/client/wiki.ts`

The explorer's right panel: loads and shows the map's page of the selected file or directory.

On a selection it shows at once what the graph already knows, then the full page when the server answers; a page already loaded for the current graph is shown directly. A static copy takes the page straight from its embedded document. Links inside a page select the node they name.

Consumes:
- The explorer store's selection, repository and graph events
- The server's `page` route, or the static copy's pages
- `marked` and `DOMPurify` as globals of vendored scripts loaded before the client
- Page HTML from wiki-lib.ts

Provides:
- The safe markdown renderer: marked followed by DOMPurify
- Selection by a click on any `[data-id]` link in the panel

Invariants:
- An answer from before the last graph or repository event is dropped
- An answer for a selection already left is kept but not shown
- Markdown is always sanitised after rendering, never before

State:
- Module-level cache of pages by node id and the ids already requested, both cleared on every graph or repository event

Facts:
- After a graph reload the old page stays until the fresh one, or the stand-in of a failed load, replaces it; scroll position and open interface rows, matched by name, are kept; a selected node gone from the graph replaces the page with a notice at once
- Interface rows of equal name on one page open together after such a refresh
- A failed page load is retried on the next selection of the node, or when a graph arrives by reload or by entering the repository again
- A failed first graph load is shown by client.ts; this panel then stays empty with a selection and shows its usual prompt without one

## Directory

- [`packages/memory-store/ts/repo_map/visualize/client/`](../client.md)

## Imports

- [`packages/memory-store/ts/repo_map/visualize/client-lib.ts`](../client-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/app.ts`](app.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/data.ts`](data.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/wiki-lib.ts`](wiki-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/types.ts`](../types.ts.md)
- [`src/frontend/lib/repo-map/dom.ts`](../../../../../../src/frontend/lib/repo-map/dom.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/visualize/client.ts`](../client.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`mountWiki`](#interface-mountWiki) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/wiki.ts:31-42` |

<a id="interface-mountWiki"></a>

**`mountWiki`** · `packages/memory-store/ts/repo_map/visualize/client/wiki.ts:31-42` · function · ×1 files · ×1 uses

```ts
export function mountWiki(wikiRegion: HTMLElement, explorerApp: ExplorerApp): void
```
