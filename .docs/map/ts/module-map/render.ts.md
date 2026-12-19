# `ts/module-map/render.ts`

Pure rendering of the module map text and selection of the paths of a narrow map.

Consumes:
- stateMarker (ts/notes/render.ts)
- FileEntry shapes

Provides:
- renderModuleMap(paths, entries)
- selectDirectoryPaths(paths, directories)
- ModuleLineEntry type

Invariants:
- File line is `- <name> — <marker> <summary>`; a folder line is its name only
- Every file path needs an entry, else it throws
- A listed directory that is no folder of the tree throws no_such_directory; "" names the root

## Directory

- [`ts/module-map/`](../module-map.md)

## Imports

- [`ts/notes/render.ts`](../notes/render.ts.md)
- [`ts/notes/types.ts`](../notes/types.ts.md)
- [`ts/types.ts`](../types.ts.md)

## Imported by

- [`ts/module-map/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`renderModuleMap`](#interface-renderModuleMap) | function | ×1 | ×1 | One line per path, indented by its folders; every file path needs its entry in `entries`. | `ts/module-map/render.ts:37-39` |
| [`selectDirectoryPaths`](#interface-selectDirectoryPaths) | function | ×1 | ×1 | The paths of a narrow module map, in the order of `paths`. | `ts/module-map/render.ts:60-69` |
| [`ModuleLineEntry`](#interface-ModuleLineEntry) | type | ×0 | ×0 | What a file line shows of a file's entry. | `ts/module-map/render.ts:13` |

<a id="interface-renderModuleMap"></a>

**`renderModuleMap`** · `ts/module-map/render.ts:37-39` · function · ×1 files · ×1 uses

```ts
export function renderModuleMap(paths: readonly string[], entries: ReadonlyMap<string, ModuleLineEntry>): string
```

One line per path, indented by its folders; every file path needs its entry in `entries`.

<a id="interface-selectDirectoryPaths"></a>

**`selectDirectoryPaths`** · `ts/module-map/render.ts:60-69` · function · ×1 files · ×1 uses

```ts
export function selectDirectoryPaths(paths: readonly string[], directories: readonly DirectoryPath[]): string[]
```

The paths of a narrow module map, in the order of `paths`.

- Each listed directory with the folder lines of its ancestors, its own files and its child folders
- "" names the root; a directory that is not a folder of `paths` throws `no_such_directory`

<a id="interface-ModuleLineEntry"></a>

**`ModuleLineEntry`** · `ts/module-map/render.ts:13` · type · ×0 files · ×0 uses

```ts
export type ModuleLineEntry
```

What a file line shows of a file's entry.
