# `ts/visualize`

The map viewer: a local web server and browser client showing a repository's map as a graph, plus a static export.

The server reads repositories live on each request, so changes need no restart. The static export writes the page, assets and graph data so it opens from file://. The browser bundle's entry is client.ts, whose pure logic sits in client-lib.ts so tests need no browser.

## Boundaries

- Depends only on views (and repo-map types as types, since the browser bundle imports types.ts)
- Used by ts/cli
- The page loads nothing from another origin

## Parent

- [`ts/`](../ts.md)

## Contents

| Name                                          | Description |
| --------------------------------------------- | --- |
| [`assets.ts`](visualize/assets.ts.md)         | Loads the viewer's assets: bundles the client script in memory and reads the stylesheet and vendored libraries. |
| [`client-lib.ts`](visualize/client-lib.ts.md) | The viewer page's pure logic: state colours, filter, reader HTML, URL fragments and start-page entries. |
| [`client.ts`](visualize/client.ts.md)         | Browser code of the viewer: start page, force-directed graph, filters, reader and live reload. |
| [`export.ts`](visualize/export.ts.md)         | Writes the viewer's static copy (page, assets and graph data) to a directory that opens from file://. |
| [`graph.ts`](visualize/graph.ts.md)           | Builds the viewer's graph document of files and directories from a repository snapshot. |
| [`page.ts`](visualize/page.ts.md)             | The viewer's HTML template for the served page and the static copy, with the content security policy. |
| [`server.ts`](visualize/server.ts.md)         | The viewer's local HTTP server: serves the page, its assets and the live repository listing and graphs. |
| [`styles.css`](visualize/styles.css.md)       | The viewer page's stylesheet with dark and light themes. |
| [`types.ts`](visualize/types.ts.md)           | Shapes of the viewer's graph document, static copy document and asset bundle. |

## Entry points

- [`ts/visualize/client.ts`](visualize/client.ts.md) — Browser bundle entry of the viewer page

## Imports from

- [`ts/`](../ts.md)
- [`ts/views/`](views.md)

## Imported by

- [`ts/cli/`](cli.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`exportViewer`](visualize/export.ts.md#interface-exportViewer) | function | ×1 | ×1 | Write the static copy of the repositories' documents of this moment to `outputDir`. | `ts/visualize/export.ts:59-67` |
| [`findAvailableRepository`](visualize/graph.ts.md#interface-findAvailableRepository) | function | ×1 | ×1 | The entry of `repositories` named `name`; throws RepositoryNotFoundError when there is none or it is not available. | `ts/visualize/graph.ts:82-89` |
| [`loadViewerAssets`](visualize/assets.ts.md#interface-loadViewerAssets) | function | ×1 | ×2 |  | `ts/visualize/assets.ts:36-39` |
| [`startViewer`](visualize/server.ts.md#interface-startViewer) | function | ×1 | ×1 | Serve the viewer until stop(); rejects for an invalid host, an address that cannot be bound or no free port. | `ts/visualize/server.ts:204-224` |

**`exportViewer`** · `ts/visualize/export.ts:59-67` · function · ×1 files · ×1 uses

```ts
export async function exportViewer(viewerExport: ViewerExport): Promise<void>
```

Write the static copy of the repositories' documents of this moment to `outputDir`.

**`findAvailableRepository`** · `ts/visualize/graph.ts:82-89` · function · ×1 files · ×1 uses

```ts
export function findAvailableRepository(repositories: readonly KnownRepository[], name: string): KnownRepository
```

The entry of `repositories` named `name`; throws RepositoryNotFoundError when there is none or it is not available.

**`loadViewerAssets`** · `ts/visualize/assets.ts:36-39` · function · ×1 files · ×2 uses

```ts
export async function loadViewerAssets(): Promise<ViewerAssets>
```

**`startViewer`** · `ts/visualize/server.ts:204-224` · function · ×1 files · ×1 uses

```ts
export async function startViewer(options: ViewerOptions): Promise<Viewer>
```

Serve the viewer until stop(); rejects for an invalid host, an address that cannot be bound or no free port.
