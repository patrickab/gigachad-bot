# `packages/memory-store/ts/repo_map/visualize/export.ts`

The viewer's static copy: `exportViewer` of the contract repo-map-viewer writes the page, its assets and the documents…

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
