# `packages/memory-store/ts/repo_map/module-map/index.ts`

Produces the module map: the repository's file tree with one summary line and note state per file.

The module map is the overview readers start from to find the file they need. This file combines the tree of mapped files, their notes and the text rendering, for the whole repository or a few directories.

Consumes:
- The working tree's tracked files and the notes in the repository's store

Provides:
- The map as markdown text

Facts:
- Narrowing to directories also narrows the work: only the shown files, and what their state needs, are read
- A directory outside the map fails instead of giving an empty map

## Directory

- [`packages/memory-store/ts/repo_map/module-map/`](../module-map.md)

## Imports

- [`packages/memory-store/ts/repo_map/module-map/render.ts`](render.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/tree.ts`](tree.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](../notes/read.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readModuleMap`](#interface-readModuleMap) | function | ×1 | ×0 | Render the module map of a repository as markdown text. | `packages/memory-store/ts/repo_map/module-map/index.ts:20-26` |
| [`ModuleMapOptions`](#interface-ModuleMapOptions) | type | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/module-map/index.ts:13` |

<a id="interface-readModuleMap"></a>

**`readModuleMap`** · `packages/memory-store/ts/repo_map/module-map/index.ts:20-26` · function · ×1 files · ×0 uses

```ts
export async function readModuleMap(repositoryDir: string, options: ModuleMapOptions = {}): Promise<string>
```

Render the module map of a repository as markdown text.

- `directories` narrows it to those directories (see selectDirectoryPaths)

<a id="interface-ModuleMapOptions"></a>

**`ModuleMapOptions`** · `packages/memory-store/ts/repo_map/module-map/index.ts:13` · type · ×0 files · ×0 uses

```ts
export type ModuleMapOptions
```
