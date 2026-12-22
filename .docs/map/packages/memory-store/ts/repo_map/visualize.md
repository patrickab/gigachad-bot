# `packages/memory-store/ts/repo_map/visualize`

?

## Parent

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Contents

| Name                                          | Description |
| --------------------------------------------- | --- |
| [`client/`](visualize/client.md)              | ? |
| [`fonts/`](visualize/fonts.md)                | ? |
| [`vendor/`](visualize/vendor.md)              | ? |
| [`assets.ts`](visualize/assets.ts.md)         | The viewer's assets: `loadViewerAssets` of the contract repo-map-visualize, the only code reading the package's own… |
| [`client-lib.ts`](visualize/client-lib.ts.md) | The viewer page's pure helpers shared by several browser modules: escaping, state order/colours/labels, the URL… |
| [`client.ts`](visualize/client.ts.md)         | The entry of the viewer's browser bundle: creates the app store, mounts the shell and the four panels, and owns the… |
| [`export.ts`](visualize/export.ts.md)         | The viewer's static copy: `exportViewer` of the contract repo-map-viewer writes the page, its assets and the documents… |
| [`graph.ts`](visualize/graph.ts.md)           | The viewer's document builder: a repository snapshot as the graph of files and directories the page draws. |
| [`page.ts`](visualize/page.ts.md)             | The viewer's HTML: one template for the served page and the static copy, plus the content security policy both carry. |
| [`server.ts`](visualize/server.ts.md)         | The viewer's server: `startViewer` of the contract repo-map-viewer serves the page, its assets and every known… |
| [`styles.css`](visualize/styles.css.md)       | The viewer's look follows gigachad-bot's UI: warm near-black or warm paper surfaces, ink instead of a colour accent,… |
| [`types.ts`](visualize/types.ts.md)           | The viewer's shared shapes: the graph document of a repository, the static copy's document and the assets. |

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
