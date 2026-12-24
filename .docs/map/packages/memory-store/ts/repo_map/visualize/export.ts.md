# `packages/memory-store/ts/repo_map/visualize/export.ts`

Writes a static copy of the map viewer to a directory, so a map can be opened from disk without a server.

Saves the viewer's page together with the map data of this moment, for one repository or for all known ones. The data goes into a script file rather than JSON, because the page has to work from `file://` without fetching.

Consumes:
- The loaded viewer assets, passed in as a value
- The listing of known repositories and each one's graph, pages and search index

Provides:
- A directory with `index.html`, `client.js`, `styles.css`, `graph.js` and `vendor/`, ready to open in a browser

Invariants:
- All map data is read before anything is written, so a failed read or an unknown name leaves the directory untouched
- File names come only from the fixed layout and the vendor names, never from a repository's name

Facts:
- Existing files of the layout are overwritten and nothing is removed, so a vendor file of an earlier export stays
- The files are written one after another without rollback: a failed write leaves a partial copy
- Exporting one unavailable repository by name fails; exporting all lists unavailable ones without a graph
- The copy holds the full page of every node, so its size grows with the whole map

## Directory

- [`packages/memory-store/ts/repo_map/visualize/`](../visualize.md)

## Imports

- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/graph.ts`](graph.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/cli/visualize.ts`](../cli/visualize.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`exportViewer`](#interface-exportViewer) | function | ×1 | ×1 | Write the static copy of the repositories' documents of this moment to `outputDir`. | `packages/memory-store/ts/repo_map/visualize/export.ts:68-76` |
| [`ViewerExport`](#interface-ViewerExport) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/visualize/export.ts:20-28` |

<a id="interface-exportViewer"></a>

**`exportViewer`** · `packages/memory-store/ts/repo_map/visualize/export.ts:68-76` · function · ×1 files · ×1 uses

```ts
export async function exportViewer(viewerExport: ViewerExport): Promise<void>
```

Write the static copy of the repositories' documents of this moment to `outputDir`.

<a id="interface-ViewerExport"></a>

**`ViewerExport`** · `packages/memory-store/ts/repo_map/visualize/export.ts:20-28` · interface · ×0 files · ×0 uses

```ts
export interface ViewerExport
```
