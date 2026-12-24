# `packages/memory-store/ts/repo_map/visualize`

The map viewer: a web page for browsing repository maps, served locally or saved as a copy that opens from disk.

It lets a person explore a map as a graph, a file tree and pages instead of reading text. The command line starts the server or writes the static copy.

Both forms load the same page, stylesheet and browser code, which is bundled on the fly without a build step. They also get their data from the same place: the graph module turns the stored map into a graph, one page per file or directory and a search index. The server reads this data when the browser asks for it and keeps the last read of each repository in memory until something on disk changes. The static copy embeds all of it in a script file, because a page opened from disk cannot fetch. In the browser, `client.ts` mounts the panels from `client/` and switches between the list of repositories and one repository's graph.

## Boundaries

- Browser code takes only types and pure helpers from here, so nothing of Node or Bun reaches the bundle
- The page loads nothing from a remote origin and uses only classic scripts, so the copy works from `file://`
- The server has no authentication: it checks the Host header and binds to loopback by default

## Where to change

- Add data to the graph, the pages or the search: `packages/memory-store/ts/repo_map/visualize/graph.ts`, `packages/memory-store/ts/repo_map/visualize/types.ts`
- Change a panel: sidebar, canvas, page or search: `packages/memory-store/ts/repo_map/visualize/client`
- Add a server route or change who may reach the viewer: `packages/memory-store/ts/repo_map/visualize/server.ts`
- Add a font or a vendored browser library: `packages/memory-store/ts/repo_map/visualize/assets.ts`, `packages/memory-store/ts/repo_map/visualize/page.ts`
- Change colours or the page frame: `packages/memory-store/ts/repo_map/visualize/styles.css`

## Parent

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Contents

| Name                                          | Description |
| --------------------------------------------- | --- |
| [`client/`](visualize/client.md)              | Browser code of the map explorer, the web page for browsing a repository's map as a picture, a file tree and pages. |
| [`assets.ts`](visualize/assets.ts.md)         | Loads the map viewer's page, bundled browser script, stylesheet, fonts and vendored libraries into memory. |
| [`client-lib.ts`](visualize/client-lib.ts.md) | Shared pure helpers of the map viewer's browser code: URL fragments, state colours, escaping, start page entries. |
| [`client.ts`](visualize/client.ts.md)         | Starts the map viewer in the browser: mounts its panels and runs the start page, top bar status and messages. |
| [`export.ts`](visualize/export.ts.md)         | Writes a static copy of the map viewer to a directory, so a map can be opened from disk without a server. |
| [`graph.ts`](visualize/graph.ts.md)           | Builds the map viewer's data: a repository's graph, the page of each file or directory, and the search index. |
| [`page.ts`](visualize/page.ts.md)             | The map viewer's HTML page, in a served and a static variant, with its content security policy. |
| [`server.ts`](visualize/server.ts.md)         | The map viewer's local web server: serves the page, its assets and the map data of every known, available repository. |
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
| [`isValidAllowedHost`](visualize/server.ts.md#interface-isValidAllowedHost) | function | ×1 | ×1 | Whether `entry` is a valid entry of `ViewerOptions.allowedHosts`. | `packages/memory-store/ts/repo_map/visualize/server.ts:226-228` |
| [`loadViewerAssets`](visualize/assets.ts.md#interface-loadViewerAssets) | function | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/visualize/assets.ts:69-84` |
| [`startViewer`](visualize/server.ts.md#interface-startViewer) | function | ×1 | ×1 | Serve the viewer until stop(); rejects for an invalid host or allowed host, an address that cannot be bound or no free… | `packages/memory-store/ts/repo_map/visualize/server.ts:263-290` |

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

**`isValidAllowedHost`** · `packages/memory-store/ts/repo_map/visualize/server.ts:226-228` · function · ×1 files · ×1 uses

```ts
export function isValidAllowedHost(entry: string): boolean
```

Whether `entry` is a valid entry of `ViewerOptions.allowedHosts`.

**`loadViewerAssets`** · `packages/memory-store/ts/repo_map/visualize/assets.ts:69-84` · function · ×1 files · ×2 uses

```ts
export async function loadViewerAssets(): Promise<ViewerAssets>
```

**`startViewer`** · `packages/memory-store/ts/repo_map/visualize/server.ts:263-290` · function · ×1 files · ×1 uses

```ts
export async function startViewer(options: ViewerOptions): Promise<Viewer>
```

Serve the viewer until stop(); rejects for an invalid host or allowed host, an address that cannot be bound or no
free port.
