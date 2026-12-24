# `packages/memory-store/ts/repo_map/visualize`

?

## Parent

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Contents

| Name                                          | Description |
| --------------------------------------------- | --- |
| [`client/`](visualize/client.md)              | ? |
| [`assets.ts`](visualize/assets.ts.md)         | Loads the map viewer's page, bundled browser script, stylesheet, fonts and vendored libraries into memory. |
| [`client-lib.ts`](visualize/client-lib.ts.md) | Shared pure helpers of the map viewer's browser code: URL fragments, state colours, escaping, start page entries. |
| [`client.ts`](visualize/client.ts.md)         | Starts the map viewer in the browser: mounts its panels and runs the start page, top bar status and messages. |
| [`export.ts`](visualize/export.ts.md)         | Writes a static copy of the map viewer to a directory, so a map can be opened from disk without a server. |
| [`graph.ts`](visualize/graph.ts.md)           | Builds the map viewer's data: a repository's graph, the page of each file or directory, and the search index. |
| [`page.ts`](visualize/page.ts.md)             | The map viewer's HTML page, in a served and a static variant, with its content security policy. |
| [`server.ts`](visualize/server.ts.md)         | The map viewer's local web server: serves the page, its assets and the map data of every known repository. |
| [`styles.css`](visualize/styles.css.md)       | The map viewer's base stylesheet: light and dark design tokens, page layout, top bar, start page and messages. |
| [`types.ts`](visualize/types.ts.md)           | Defines the data shapes the map viewer's server, static copy and browser code exchange. |

## Entry points

- [`packages/memory-store/ts/repo_map/visualize/client.ts`](visualize/client.ts.md) — Browser client of the map viewer

## Imports from

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
- [`packages/memory-store/ts/repo_map/analysis/`](analysis.md)
- [`packages/memory-store/ts/repo_map/module-map/`](module-map.md)
- [`packages/memory-store/ts/repo_map/views/`](views.md)

## Imported by

- [`packages/memory-store/ts/repo_map/cli/`](cli.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`exportViewer`](visualize/export.ts.md#interface-exportViewer) | function | ×1 | ×1 | Write the static copy of the repositories' documents of this moment to `outputDir`. | `packages/memory-store/ts/repo_map/visualize/export.ts:68-76` |
| [`findAvailableRepository`](visualize/graph.ts.md#interface-findAvailableRepository) | function | ×1 | ×1 | The entry of `repositories` named `name`; throws RepositoryNotFoundError when there is none or it is not available. | `packages/memory-store/ts/repo_map/visualize/graph.ts:197-204` |
| [`isValidAllowedHost`](visualize/server.ts.md#interface-isValidAllowedHost) | function | ×1 | ×1 | Whether `entry` is a valid entry of `ViewerOptions.allowedHosts`. | `packages/memory-store/ts/repo_map/visualize/server.ts:225-227` |
| [`loadViewerAssets`](visualize/assets.ts.md#interface-loadViewerAssets) | function | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/visualize/assets.ts:69-84` |
| [`startViewer`](visualize/server.ts.md#interface-startViewer) | function | ×1 | ×1 | Serve the viewer until stop(); rejects for an invalid host or allowed host, an address that cannot be bound or no free… | `packages/memory-store/ts/repo_map/visualize/server.ts:262-289` |

**`exportViewer`** · `packages/memory-store/ts/repo_map/visualize/export.ts:68-76` · function · ×1 files · ×1 uses

```ts
export async function exportViewer(viewerExport: ViewerExport): Promise<void>
```

Write the static copy of the repositories' documents of this moment to `outputDir`.

**`findAvailableRepository`** · `packages/memory-store/ts/repo_map/visualize/graph.ts:197-204` · function · ×1 files · ×1 uses

```ts
export function findAvailableRepository(repositories: readonly KnownRepository[], name: string): KnownRepository
```

The entry of `repositories` named `name`; throws RepositoryNotFoundError when there is none or it is not available.

**`isValidAllowedHost`** · `packages/memory-store/ts/repo_map/visualize/server.ts:225-227` · function · ×1 files · ×1 uses

```ts
export function isValidAllowedHost(entry: string): boolean
```

Whether `entry` is a valid entry of `ViewerOptions.allowedHosts`.

**`loadViewerAssets`** · `packages/memory-store/ts/repo_map/visualize/assets.ts:69-84` · function · ×1 files · ×2 uses

```ts
export async function loadViewerAssets(): Promise<ViewerAssets>
```

**`startViewer`** · `packages/memory-store/ts/repo_map/visualize/server.ts:262-289` · function · ×1 files · ×1 uses

```ts
export async function startViewer(options: ViewerOptions): Promise<Viewer>
```

Serve the viewer until stop(); rejects for an invalid host or allowed host, an address that cannot be bound or no
free port.
