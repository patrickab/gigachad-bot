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
| [`canvas-lib.ts`](client/canvas-lib.ts.md)       | Computes the explorer canvas's circle layout, folding, import neighbourhoods and label choice, without a browser. |
| [`canvas.css`](client/canvas.css.md)             | Styles the explorer's canvas area: drawing surface, fit/imports/focus controls, legend and hint. |
| [`canvas.ts`](client/canvas.ts.md)               | The explorer's centre canvas: draws the repository as zoomable nested circles with imports, legend and focus mode. |
| [`data.ts`](client/data.ts.md)                   | Loads the explorer's data, from the document embedded in a static copy or from the server's API. |
| [`dom.ts`](client/dom.ts.md)                     | Small DOM helpers of the explorer page, among them the one place where HTML is inserted into it. |
| [`palette-lib.ts`](client/palette-lib.ts.md)     | Ranks files and directories for a search query in the explorer and builds the result rows with matches marked. |
| [`palette.css`](client/palette.css.md)           | Styles the explorer's search overlay: backdrop, card, search field, result rows and status line. |
| [`palette.ts`](client/palette.ts.md)             | The explorer's search overlay (Ctrl+K): finds files and directories as you type and selects the chosen one. |
| [`shell.ts`](client/shell.ts.md)                 | The explorer page's frame: top bar buttons, collapsible sidebar and the closable, resizable page panel. |
| [`sidebar-lib.ts`](client/sidebar-lib.ts.md)     | Turns a repository graph into the explorer sidebar's file tree and the rows visible for a set of open directories. |
| [`sidebar.css`](client/sidebar.css.md)           | Styles the explorer's sidebar: repository switcher, search button and file tree. |
| [`sidebar.ts`](client/sidebar.ts.md)             | The explorer's left sidebar: repository switcher, search button and the repository's file tree. |
| [`test-fixtures.ts`](client/test-fixtures.ts.md) | Sample graph nodes, a small graph and a file note for the tests of the explorer's browser logic. |
| [`wiki-lib.ts`](client/wiki-lib.ts.md)           | Builds the HTML of a file's or directory's page in the explorer: state, note or overview, imports and interfaces. |
| [`wiki.css`](client/wiki.css.md)                 | Styles the explorer's page panel: page head, sections, path lists, interface rows and rendered markdown. |
| [`wiki.ts`](client/wiki.ts.md)                   | The explorer's right panel: loads and shows the map's page of the selected file or directory. |

## Imports from

- [`packages/memory-store/ts/repo_map/`](../../repo_map.md)
- [`packages/memory-store/ts/repo_map/visualize/`](../visualize.md)

## Imported by

- [`packages/memory-store/ts/repo_map/visualize/`](../visualize.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`$`](client/dom.ts.md#interface-$) | function | ×1 | ×17 | The element `selector` names; the page template guarantees it exists. | `packages/memory-store/ts/repo_map/visualize/client/dom.ts:9-11` |
| [`ExplorerApp`](client/app.ts.md#interface-ExplorerApp) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/app.ts:60-74` |
| [`ExplorerEvent`](client/app.ts.md#interface-ExplorerEvent) | type | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/app.ts:45-58` |
| [`createExplorerApp`](client/app.ts.md#interface-createExplorerApp) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/app.ts:126-250` |
| [`errorMessage`](client/dom.ts.md#interface-errorMessage) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/dom.ts:18-20` |
| [`insertHtml`](client/dom.ts.md#interface-insertHtml) | function | ×1 | ×6 |  | `packages/memory-store/ts/repo_map/visualize/client/dom.ts:13-16` |
| [`loadSummary`](client/data.ts.md#interface-loadSummary) | function | ×1 | ×1 | What the start page shows of a repository: the server's summary, in a static copy that of the embedded graph. | `packages/memory-store/ts/repo_map/visualize/client/data.ts:61-70` |
| [`mountCanvas`](client/canvas.ts.md#interface-mountCanvas) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/canvas.ts:229-260` |
| [`mountPalette`](client/palette.ts.md#interface-mountPalette) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/palette.ts:47-54` |
| [`mountShell`](client/shell.ts.md#interface-mountShell) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/shell.ts:23-30` |
| [`mountSidebar`](client/sidebar.ts.md#interface-mountSidebar) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/sidebar.ts:45-62` |
| [`mountWiki`](client/wiki.ts.md#interface-mountWiki) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/wiki.ts:44-55` |
| [`staticDocument`](client/data.ts.md#interface-staticDocument) | constant | ×1 | ×3 | The static copy's document; undefined on the served page. | `packages/memory-store/ts/repo_map/visualize/client/data.ts:14` |

**`$`** · `packages/memory-store/ts/repo_map/visualize/client/dom.ts:9-11` · function · ×1 files · ×17 uses

```ts
export function $(selector: string, root: ParentNode = document): HTMLElement
```

The element `selector` names; the page template guarantees it exists.

**`ExplorerApp`** · `packages/memory-store/ts/repo_map/visualize/client/app.ts:60-74` · interface · ×1 files · ×1 uses

```ts
export interface ExplorerApp
```

**`ExplorerEvent`** · `packages/memory-store/ts/repo_map/visualize/client/app.ts:45-58` · type · ×1 files · ×1 uses

```ts
export type ExplorerEvent
```

**`createExplorerApp`** · `packages/memory-store/ts/repo_map/visualize/client/app.ts:126-250` · function · ×1 files · ×1 uses

```ts
export function createExplorerApp(): ExplorerApp
```

**`errorMessage`** · `packages/memory-store/ts/repo_map/visualize/client/dom.ts:18-20` · function · ×1 files · ×1 uses

```ts
export function errorMessage(error: unknown): string
```

**`insertHtml`** · `packages/memory-store/ts/repo_map/visualize/client/dom.ts:13-16` · function · ×1 files · ×6 uses

```ts
export function insertHtml(element: HTMLElement, html: string): void
```

**`loadSummary`** · `packages/memory-store/ts/repo_map/visualize/client/data.ts:61-70` · function · ×1 files · ×1 uses

```ts
export async function loadSummary(repository: string): Promise<RepositorySummary>
```

What the start page shows of a repository: the server's summary, in a static copy that of the embedded graph.

**`mountCanvas`** · `packages/memory-store/ts/repo_map/visualize/client/canvas.ts:229-260` · function · ×1 files · ×1 uses

```ts
export function mountCanvas(canvasRegion: HTMLElement, explorerApp: ExplorerApp): void
```

**`mountPalette`** · `packages/memory-store/ts/repo_map/visualize/client/palette.ts:47-54` · function · ×1 files · ×1 uses

```ts
export function mountPalette(paletteRegion: HTMLElement, explorerApp: ExplorerApp): void
```

**`mountShell`** · `packages/memory-store/ts/repo_map/visualize/client/shell.ts:23-30` · function · ×1 files · ×1 uses

```ts
export function mountShell(app: ExplorerApp): void
```

**`mountSidebar`** · `packages/memory-store/ts/repo_map/visualize/client/sidebar.ts:45-62` · function · ×1 files · ×1 uses

```ts
export function mountSidebar(sidebarRegion: HTMLElement, explorerApp: ExplorerApp): void
```

**`mountWiki`** · `packages/memory-store/ts/repo_map/visualize/client/wiki.ts:44-55` · function · ×1 files · ×1 uses

```ts
export function mountWiki(wikiRegion: HTMLElement, explorerApp: ExplorerApp): void
```

**`staticDocument`** · `packages/memory-store/ts/repo_map/visualize/client/data.ts:14` · constant · ×1 files · ×3 uses

```ts
export const staticDocument: StaticDocument | undefined
```

The static copy's document; undefined on the served page.
