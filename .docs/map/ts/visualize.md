# `ts/visualize`

The map viewer: a local web server and browser client showing a repository's map as a graph, plus a static export.

The server reads repositories live, so changes need no restart: the graph is read at each request, while each node's page (the full map view of ts/views) and the search index come from the repository's last read as long as a check at the request shows nothing changed. The static export writes the page, assets and these documents so it opens from file://. The browser bundle's entry is client.ts, which creates the app store and mounts the panel modules of client/; pure logic shared by several of them sits in client-lib.ts so tests need no browser.

## Boundaries

- Depends only on views (and repo-map types as types, since the browser bundle imports types.ts)
- Used by ts/cli
- The page loads nothing from another origin

## Parent

- [`ts/`](../ts.md)

## Contents

| Name                                          | Description |
| --------------------------------------------- | --- |
| [`client/`](visualize/client.md)              | The viewer's browser modules: the app store with URL-driven state and history, and one module per page panel. |
| [`fonts/`](visualize/fonts.md)                | ? |
| [`assets.ts`](visualize/assets.ts.md)         | Loads the viewer's assets: bundles the client in memory, builds both pages, reads stylesheets and vendor files. |
| [`client-lib.ts`](visualize/client-lib.ts.md) | Pure helpers shared by the viewer's browser modules: node id rule, escaping, state colours, URL fragment, start page. |
| [`client.ts`](visualize/client.ts.md)         | Entry of the viewer's browser bundle: creates the app store, mounts shell and panels, owns start view and status. |
| [`export.ts`](visualize/export.ts.md)         | Writes the viewer's static copy (page, assets, graphs, pages, search indexes) to a directory that opens from file://. |
| [`graph.ts`](visualize/graph.ts.md)           | Builds the viewer's documents of a repository: the file and directory graph, each node's page, the search index. |
| [`page.ts`](visualize/page.ts.md)             | The viewer's HTML template for the served page and the static copy, with the content security policy. |
| [`server.ts`](visualize/server.ts.md)         | The viewer's local HTTP server: the page, its assets, and live listing, graphs, node pages and search index. |
| [`styles.css`](visualize/styles.css.md)       | The viewer page's base stylesheet: theme tokens, top bar, the three-column layout, start view, toast and load error. |
| [`types.ts`](visualize/types.ts.md)           | Shapes of the viewer's documents: graph, node page, search index, static copy document and asset bundle. |

## Entry points

- [`ts/visualize/client.ts`](visualize/client.ts.md) — Browser bundle entry of the viewer page

## Imports from

- [`ts/`](../ts.md)
- [`ts/analysis/`](analysis.md)
- [`ts/module-map/`](module-map.md)
- [`ts/views/`](views.md)

## Imported by

- [`ts/cli/`](cli.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`exportViewer`](visualize/export.ts.md#interface-exportViewer) | function | ×1 | ×1 | Write the static copy of the repositories' documents of this moment to `outputDir`. | `ts/visualize/export.ts:68-76` |
| [`findAvailableRepository`](visualize/graph.ts.md#interface-findAvailableRepository) | function | ×1 | ×1 | The entry of `repositories` named `name`; throws RepositoryNotFoundError when there is none or it is not available. | `ts/visualize/graph.ts:197-204` |
| [`isValidAllowedHost`](visualize/server.ts.md#interface-isValidAllowedHost) | function | ×1 | ×1 | Whether `entry` is a valid entry of `ViewerOptions.allowedHosts`. | `ts/visualize/server.ts:225-227` |
| [`loadViewerAssets`](visualize/assets.ts.md#interface-loadViewerAssets) | function | ×1 | ×2 |  | `ts/visualize/assets.ts:69-84` |
| [`startViewer`](visualize/server.ts.md#interface-startViewer) | function | ×1 | ×1 | Serve the viewer until stop(); rejects for an invalid host or allowed host, an address that cannot be bound or no free… | `ts/visualize/server.ts:262-289` |

**`exportViewer`** · `ts/visualize/export.ts:68-76` · function · ×1 files · ×1 uses

```ts
export async function exportViewer(viewerExport: ViewerExport): Promise<void>
```

Write the static copy of the repositories' documents of this moment to `outputDir`.

**`findAvailableRepository`** · `ts/visualize/graph.ts:197-204` · function · ×1 files · ×1 uses

```ts
export function findAvailableRepository(repositories: readonly KnownRepository[], name: string): KnownRepository
```

The entry of `repositories` named `name`; throws RepositoryNotFoundError when there is none or it is not available.

**`isValidAllowedHost`** · `ts/visualize/server.ts:225-227` · function · ×1 files · ×1 uses

```ts
export function isValidAllowedHost(entry: string): boolean
```

Whether `entry` is a valid entry of `ViewerOptions.allowedHosts`.

**`loadViewerAssets`** · `ts/visualize/assets.ts:69-84` · function · ×1 files · ×2 uses

```ts
export async function loadViewerAssets(): Promise<ViewerAssets>
```

**`startViewer`** · `ts/visualize/server.ts:262-289` · function · ×1 files · ×1 uses

```ts
export async function startViewer(options: ViewerOptions): Promise<Viewer>
```

Serve the viewer until stop(); rejects for an invalid host or allowed host, an address that cannot be bound or no
free port.
