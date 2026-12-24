# `packages/memory-store/ts/repo_map/module-map/render.ts`

Formats the module map as an indented text tree and picks the lines of a map narrowed to some directories.

Consumes:
- The memory store's tree renderer, which owns indentation, bullets and separators
- The state markers defined with the file notes

Provides:
- One line per file with its state marker and summary; a folder line is its name only
- The path selection of a narrow map: each listed directory's files and child folders below its ancestors' lines

Invariants:
- Every file path to render needs an entry; a missing one throws
- It does no I/O and derives no summary: it shows what the entry carries

Facts:
- A narrow map is not recursive: child folders appear as names without their content
- An unknown directory raises `no_such_directory`

## Directory

- [`packages/memory-store/ts/repo_map/module-map/`](../module-map.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../../plugin-kit.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/unit.ts`](../analysis/languages/unit.ts.md)
- [`packages/memory-store/ts/repo_map/notes/render.ts`](../notes/render.ts.md)
- [`packages/memory-store/ts/repo_map/notes/types.ts`](../notes/types.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/module-map/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`renderModuleMap`](#interface-renderModuleMap) | function | ×1 | ×1 | One line per path, indented by its folders; every file path needs its entry in `entries`. | `packages/memory-store/ts/repo_map/module-map/render.ts:38-40` |
| [`selectDirectoryPaths`](#interface-selectDirectoryPaths) | function | ×1 | ×1 | The paths of a narrow module map, in the order of `paths`. | `packages/memory-store/ts/repo_map/module-map/render.ts:62-71` |
| [`ModuleLineEntry`](#interface-ModuleLineEntry) | type | ×0 | ×0 | What a file line shows of a file's entry. | `packages/memory-store/ts/repo_map/module-map/render.ts:16` |

<a id="interface-renderModuleMap"></a>

**`renderModuleMap`** · `packages/memory-store/ts/repo_map/module-map/render.ts:38-40` · function · ×1 files · ×1 uses

```ts
export function renderModuleMap(paths: readonly string[], entries: ReadonlyMap<string, ModuleLineEntry>): string
```

One line per path, indented by its folders; every file path needs its entry in `entries`.

<a id="interface-selectDirectoryPaths"></a>

**`selectDirectoryPaths`** · `packages/memory-store/ts/repo_map/module-map/render.ts:62-71` · function · ×1 files · ×1 uses

```ts
export function selectDirectoryPaths(paths: readonly string[], directories: readonly DirectoryPath[]): string[]
```

The paths of a narrow module map, in the order of `paths`.

- Each listed directory with the folder lines of its ancestors, its own files and its child folders
- "" names the root; a directory that is not a folder of `paths` throws `no_such_directory`

<a id="interface-ModuleLineEntry"></a>

**`ModuleLineEntry`** · `packages/memory-store/ts/repo_map/module-map/render.ts:16` · type · ×0 files · ×0 uses

```ts
export type ModuleLineEntry
```

What a file line shows of a file's entry.
