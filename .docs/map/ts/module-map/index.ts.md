# `ts/module-map/index.ts`

Composes the repository tree, per-file entries and rendering into the module map text.

Consumes:
- readTree (tree.ts)
- readEntries (ts/notes/read.ts)
- renderModuleMap, selectDirectoryPaths (render.ts)

Provides:
- readModuleMap(repositoryDir, {directories?, store?, root?}) -> markdown

Invariants:
- A narrow map reads only the files it shows and what their state needs

## Directory

- [`ts/module-map/`](../module-map.md)

## Imports

- [`ts/module-map/render.ts`](render.ts.md)
- [`ts/module-map/tree.ts`](tree.ts.md)
- [`ts/notes/read.ts`](../notes/read.ts.md)
- [`ts/types.ts`](../types.ts.md)

## Imported by

- [`ts/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readModuleMap`](#interface-readModuleMap) | function | ×1 | ×0 | Render the module map of a repository as markdown text. | `ts/module-map/index.ts:20-26` |
| [`ModuleMapOptions`](#interface-ModuleMapOptions) | type | ×0 | ×0 |  | `ts/module-map/index.ts:13` |

<a id="interface-readModuleMap"></a>

**`readModuleMap`** · `ts/module-map/index.ts:20-26` · function · ×1 files · ×0 uses

```ts
export async function readModuleMap(repositoryDir: string, options: ModuleMapOptions = {}): Promise<string>
```

Render the module map of a repository as markdown text.

- `directories` narrows it to those directories (see selectDirectoryPaths)

<a id="interface-ModuleMapOptions"></a>

**`ModuleMapOptions`** · `ts/module-map/index.ts:13` · type · ×0 files · ×0 uses

```ts
export type ModuleMapOptions
```
