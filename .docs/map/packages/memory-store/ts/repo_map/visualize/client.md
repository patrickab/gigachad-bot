# `packages/memory-store/ts/repo_map/visualize/client`

?

## Parent

- [`packages/memory-store/ts/repo_map/visualize/`](../visualize.md)

## Contents

| Name                                             | Description |
| ------------------------------------------------ | --- |
| [`app.ts`](client/app.ts.md)                     | The explorer's app store (contract explorer-client): state, events, URL fragment navigation, history, title, theme,… |
| [`canvas-lib.ts`](client/canvas-lib.ts.md)       | The canvas's pure logic: the deterministic layout of the directory tree, folding (which node stands for which at a… |
| [`canvas.css`](client/canvas.css.md)             | The canvas's content (client/canvas.ts), inside #canvas: the drawing surface, the fit, imports and focus controls, and… |
| [`canvas.ts`](client/canvas.ts.md)               | The centre canvas (region `#canvas`): the repository as nested circles on an infinite canvas with semantic zoom, its… |
| [`data.ts`](client/data.ts.md)                   | The one home of "static copy or served": the static copy's document, or GET requests to the server's API. |
| [`dom.ts`](client/dom.ts.md)                     | DOM helpers every browser module of the viewer shares: element lookup and the one place HTML reaches the DOM. |
| [`palette-lib.ts`](client/palette-lib.ts.md)     | The search palette's pure logic: ranking the search index's entries for a query and marking what matched. |
| [`palette.css`](client/palette.css.md)           | The search palette (client/palette.ts) inside #palette: a blurred backdrop over the page and a floating card with the… |
| [`palette.ts`](client/palette.ts.md)             | The search palette (region `#palette`): an overlay that ranks the shown repository's nodes as the user types and… |
| [`shell.ts`](client/shell.ts.md)                 | The page's frame around the regions: the top bar's buttons, the left sidebar's collapse and the right page panel's… |
| [`sidebar-lib.ts`](client/sidebar-lib.ts.md)     | The sidebar's pure logic: the file tree model of a graph document and the rows a set of open directories shows. |
| [`sidebar.css`](client/sidebar.css.md)           | The sidebar (client/sidebar.ts) inside #sidebar: the sticky header with the repository switcher and the search trigger,… |
| [`sidebar.ts`](client/sidebar.ts.md)             | The left sidebar (region `#sidebar`): the repository switcher, the search trigger and the repository's file tree. |
| [`test-fixtures.ts`](client/test-fixtures.ts.md) | Graph nodes, a small graph and a note shared by the tests of the viewer's pure browser logic; never bundled. |
| [`wiki-lib.ts`](client/wiki-lib.ts.md)           | The wiki panel's pure logic: the HTML of a node's page (contract explorer-api `NodePage`) and of the stand-in the panel… |
| [`wiki.css`](client/wiki.css.md)                 | The wiki panel's page (client/wiki.ts and wiki-lib.ts), inside #wiki: head, sections, path lists, interfaces and… |
| [`wiki.ts`](client/wiki.ts.md)                   | The right panel (region `#wiki`): the store's page of the selected node (contract explorer-api `NodePage`). |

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
| [`createExplorerApp`](client/app.ts.md#interface-createExplorerApp) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/app.ts:126-246` |
| [`errorMessage`](client/dom.ts.md#interface-errorMessage) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/dom.ts:18-20` |
| [`insertHtml`](client/dom.ts.md#interface-insertHtml) | function | ×1 | ×6 |  | `packages/memory-store/ts/repo_map/visualize/client/dom.ts:13-16` |
| [`loadGraph`](client/data.ts.md#interface-loadGraph) | function | ×1 | ×1 | A repository's graph document; rejects for a repository the source holds no graph of. | `packages/memory-store/ts/repo_map/visualize/client/data.ts:34-39` |
| [`mountCanvas`](client/canvas.ts.md#interface-mountCanvas) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/canvas.ts:229-260` |
| [`mountPalette`](client/palette.ts.md#interface-mountPalette) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/palette.ts:47-54` |
| [`mountShell`](client/shell.ts.md#interface-mountShell) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/shell.ts:23-30` |
| [`mountSidebar`](client/sidebar.ts.md#interface-mountSidebar) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/sidebar.ts:45-62` |
| [`mountWiki`](client/wiki.ts.md#interface-mountWiki) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/visualize/client/wiki.ts:44-55` |
| [`staticDocument`](client/data.ts.md#interface-staticDocument) | constant | ×1 | ×3 | The static copy's document; undefined on the served page. | `packages/memory-store/ts/repo_map/visualize/client/data.ts:13` |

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

**`createExplorerApp`** · `packages/memory-store/ts/repo_map/visualize/client/app.ts:126-246` · function · ×1 files · ×1 uses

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

**`loadGraph`** · `packages/memory-store/ts/repo_map/visualize/client/data.ts:34-39` · function · ×1 files · ×1 uses

```ts
export async function loadGraph(repository: string): Promise<MapGraph>
```

A repository's graph document; rejects for a repository the source holds no graph of.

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

**`staticDocument`** · `packages/memory-store/ts/repo_map/visualize/client/data.ts:13` · constant · ×1 files · ×3 uses

```ts
export const staticDocument: StaticDocument | undefined
```

The static copy's document; undefined on the served page.
