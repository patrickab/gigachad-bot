# `packages/memory-store/ts/repo_map/module-map/index.ts`

Module map entry: the tree, the entry of each shown file and rendering, composed into one read.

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
