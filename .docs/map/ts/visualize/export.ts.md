# `ts/visualize/export.ts`

Writes the viewer's static copy (page, assets, graphs, pages, search indexes) to a directory that opens from file://.

Consumes:
- listRepositories (ts/index.ts)
- findAvailableRepository, readKnownRepositoryDocuments (ts/visualize/graph.ts)
- ViewerAssets, StaticDocument (ts/visualize/types.ts)

Provides:
- exportViewer({repository, outputDir, assets, root?})

Invariants:
- Layout is fixed: index.html, client.js, styles.css, vendor/<name>, graph.js; file names never come from a repository name
- graph.js is the single assignment of window.REPO_MAP_STATIC to a StaticDocument
- Every document is read before anything is written, so a failing read or unknown name leaves the directory as it was
- Without a repository: every listed entry, graph, pages and search index for available ones; with a name: that one only

## Directory

- [`ts/visualize/`](../visualize.md)

## Imports

- [`ts/index.ts`](../index.ts.md)
- [`ts/visualize/graph.ts`](graph.ts.md)
- [`ts/visualize/types.ts`](types.ts.md)

## Imported by

- [`ts/cli/visualize.ts`](../cli/visualize.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`exportViewer`](#interface-exportViewer) | function | ×1 | ×1 | Write the static copy of the repositories' documents of this moment to `outputDir`. | `ts/visualize/export.ts:68-76` |
| [`ViewerExport`](#interface-ViewerExport) | interface | ×0 | ×0 |  | `ts/visualize/export.ts:20-28` |

<a id="interface-exportViewer"></a>

**`exportViewer`** · `ts/visualize/export.ts:68-76` · function · ×1 files · ×1 uses

```ts
export async function exportViewer(viewerExport: ViewerExport): Promise<void>
```

Write the static copy of the repositories' documents of this moment to `outputDir`.

<a id="interface-ViewerExport"></a>

**`ViewerExport`** · `ts/visualize/export.ts:20-28` · interface · ×0 files · ×0 uses

```ts
export interface ViewerExport
```
