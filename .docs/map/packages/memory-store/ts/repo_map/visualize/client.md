# `packages/memory-store/ts/repo_map/visualize/client`

Browser code of the map explorer, the web page for browsing a repository's map as a picture, a file tree and pages.

The page runs in two forms: served live by repo-map, or exported as a static copy that carries its data and sends no request. `data.ts` hides that difference for the repository list and the graph; the store, the page panel and the search check themselves whether they run in a static copy. The central store in `app.ts` takes the shown repository and the selected file or directory from the URL (a static copy of a single repository opens on that one when the URL names none), loads the graph (the map's files, directories and imports) and, on a served page, keeps fetching it again. The sidebar, canvas, page panel and search never call each other: they ask the store for a change and redraw on the events it sends. A page or search index that arrives after the repository or graph has changed is dropped, and so is a graph or repository list that arrives after another repository was opened. The files ending in `-lib.ts` hold the panels' calculations, and the HTML of the page panel and of the search's result rows, without browser access, so they are tested alone.

## Boundaries

- Panels depend on the store and never on each other
- The `-lib.ts` files must not access the DOM
- Strings from the map reach the page's HTML only escaped or through the sanitising markdown renderer
- Requests use URLs relative to the page, so it works behind a proxy under a path prefix

## Where to change

- Change what the page of a selected file or directory shows: `packages/memory-store/ts/repo_map/visualize/client/wiki-lib.ts`, `packages/memory-store/ts/repo_map/visualize/client/wiki.css`
- Change how search results are matched and ordered: `packages/memory-store/ts/repo_map/visualize/client/palette-lib.ts`
- Change circle layout, folding or which imports are drawn: `packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts`, `packages/memory-store/ts/repo_map/visualize/client/canvas.ts`
- Change navigation, browser history or live reload: `packages/memory-store/ts/repo_map/visualize/client/app.ts`
- Change the colours of the selection's imports and importers: `packages/memory-store/ts/repo_map/visualize/client/canvas.css`

## Parent

- [`packages/memory-store/ts/repo_map/visualize/`](../visualize.md)

## Contents

| Name                                             | Description |
| ------------------------------------------------ | --- |
| [`app.ts`](client/app.ts.md)                     | The map explorer page's central store: shown repository, selection, theme, URL navigation and live graph reload. |
| [`canvas.css`](client/canvas.css.md)             | Styles the explorer's canvas area: drawing surface, fit/imports/focus controls, legend and hint. |
| [`data.ts`](client/data.ts.md)                   | Loads the explorer's data, from the document embedded in a static copy or from the server's API. |
| [`palette.css`](client/palette.css.md)           | Styles the explorer's search overlay: backdrop, card, search field, result rows and status line. |
| [`palette.ts`](client/palette.ts.md)             | The explorer's search overlay (Ctrl+K): finds files and directories as you type and selects the chosen one. |
| [`shell.ts`](client/shell.ts.md)                 | The explorer page's frame: top bar buttons, collapsible sidebar and the closable, resizable page panel. |
| [`sidebar.css`](client/sidebar.css.md)           | Styles the explorer's sidebar: repository switcher, search button and file tree. |
| [`sidebar.ts`](client/sidebar.ts.md)             | The explorer's left sidebar: repository switcher, search button and the repository's file tree. |
| [`test-fixtures.ts`](client/test-fixtures.ts.md) | Sample graph nodes, a small graph and a file note for the tests of the explorer's browser logic. |
| [`wiki-lib.ts`](client/wiki-lib.ts.md)           | Builds the HTML of a file's or directory's page in the explorer: state, note or overview, imports and interfaces. |
| [`wiki.css`](client/wiki.css.md)                 | Styles the explorer's page panel: page head, sections, path lists, interface rows and rendered markdown. |
| [`wiki.ts`](client/wiki.ts.md)                   | The explorer's right panel: loads and shows the map's page of the selected file or directory. |

## Imports from

- [`packages/memory-store/ts/repo_map/`](../../repo_map.md)
- [`packages/memory-store/ts/repo_map/notes/`](../notes.md)
- [`packages/memory-store/ts/repo_map/visualize/`](../visualize.md)
- [`src/frontend/lib/repo-map/`](../../../../../src/frontend/lib/repo-map.md)

## Imported by

- [`packages/memory-store/ts/repo_map/visualize/`](../visualize.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ExplorerApp`](client/app.ts.md#interface-ExplorerApp) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/app.ts:26-39` |
| [`createExplorerApp`](client/app.ts.md#interface-createExplorerApp) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/app.ts:85-212` |
| [`loadSummary`](client/data.ts.md#interface-loadSummary) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/data.ts:52-61` |
| [`mountPalette`](client/palette.ts.md#interface-mountPalette) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/palette.ts:35-42` |
| [`mountShell`](client/shell.ts.md#interface-mountShell) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/shell.ts:10-17` |
| [`mountSidebar`](client/sidebar.ts.md#interface-mountSidebar) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/sidebar.ts:33-50` |
| [`mountWiki`](client/wiki.ts.md#interface-mountWiki) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/wiki.ts:31-42` |
| [`staticDocument`](client/data.ts.md#interface-staticDocument) | constant | ×1 | ×3 | Undefined on the served page. | `packages/memory-store/ts/repo_map/visualize/client/data.ts:8` |

**`ExplorerApp`** · `packages/memory-store/ts/repo_map/visualize/client/app.ts:26-39` · interface · ×1 files · ×1 uses

```ts
export interface ExplorerApp
```

**`createExplorerApp`** · `packages/memory-store/ts/repo_map/visualize/client/app.ts:85-212` · function · ×1 files · ×1 uses

```ts
export function createExplorerApp(): ExplorerApp
```

**`loadSummary`** · `packages/memory-store/ts/repo_map/visualize/client/data.ts:52-61` · function · ×1 files · ×1 uses

```ts
export async function loadSummary(repository: string): Promise<RepositorySummary>
```

**`mountPalette`** · `packages/memory-store/ts/repo_map/visualize/client/palette.ts:35-42` · function · ×1 files · ×1 uses

```ts
export function mountPalette(paletteRegion: HTMLElement, explorerApp: ExplorerApp): void
```

**`mountShell`** · `packages/memory-store/ts/repo_map/visualize/client/shell.ts:10-17` · function · ×1 files · ×1 uses

```ts
export function mountShell(app: ExplorerApp): void
```

**`mountSidebar`** · `packages/memory-store/ts/repo_map/visualize/client/sidebar.ts:33-50` · function · ×1 files · ×1 uses

```ts
export function mountSidebar(sidebarRegion: HTMLElement, explorerApp: ExplorerApp): void
```

**`mountWiki`** · `packages/memory-store/ts/repo_map/visualize/client/wiki.ts:31-42` · function · ×1 files · ×1 uses

```ts
export function mountWiki(wikiRegion: HTMLElement, explorerApp: ExplorerApp): void
```

**`staticDocument`** · `packages/memory-store/ts/repo_map/visualize/client/data.ts:8` · constant · ×1 files · ×3 uses

```ts
export const staticDocument: StaticDocument | undefined
```

Undefined on the served page.
