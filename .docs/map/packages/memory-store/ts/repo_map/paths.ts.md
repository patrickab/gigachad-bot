# `packages/memory-store/ts/repo_map/paths.ts`

Helpers on repository-relative paths: parent and enclosing directories, and an ordering that ignores the locale.

Consumes:
- The `DirectoryPath` type of repo-map

Provides:
- One form of the root and of path order for the analysis, the views, the scout passes and the map viewer's browser code

Invariants:
- No Node or Bun at run time, because browser code imports it

Facts:
- The root is the empty string for `parentDirectoryOf` and `isBelow`, but `directoriesAbove` names it `.`

## Directory

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Imports

- [`packages/memory-store/ts/repo_map/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/affected-tests.ts`](affected-tests.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/python.ts`](analysis/languages/python.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/rust.ts`](analysis/languages/rust.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/typescript.ts`](analysis/languages/typescript.ts.md)
- [`packages/memory-store/ts/repo_map/checks/check-pass.ts`](checks/check-pass.ts.md)
- [`packages/memory-store/ts/repo_map/checks/records.ts`](checks/records.ts.md)
- [`packages/memory-store/ts/repo_map/cli/populate.ts`](cli/populate.ts.md)
- [`packages/memory-store/ts/repo_map/explore/coupling.ts`](explore/coupling.ts.md)
- [`packages/memory-store/ts/repo_map/folder-moves.ts`](folder-moves.ts.md)
- [`packages/memory-store/ts/repo_map/map-addresses.ts`](map-addresses.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/tree.ts`](module-map/tree.ts.md)
- [`packages/memory-store/ts/repo_map/notes/interfaces.ts`](notes/interfaces.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](notes/read.ts.md)
- [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](notes/snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/pages/overviews.ts`](pages/overviews.ts.md)
- [`packages/memory-store/ts/repo_map/pages/page.ts`](pages/page.ts.md)
- [`packages/memory-store/ts/repo_map/populate/overview-pass.ts`](populate/overview-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/report.ts`](populate/report.ts.md)
- [`packages/memory-store/ts/repo_map/render/pages.ts`](render/pages.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/directory-views.ts`](scouting/directory-views.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/measure.ts`](scouting/measure.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/split.ts`](scouting/split.ts.md)
- [`packages/memory-store/ts/repo_map/usage.ts`](usage.ts.md)
- [`packages/memory-store/ts/repo_map/views/render.ts`](views/render.ts.md)
- [`packages/memory-store/ts/repo_map/views/views.ts`](views/views.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client-lib.ts`](visualize/client-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/canvas-lib.ts`](visualize/client/canvas-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/palette-lib.ts`](visualize/client/palette-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/client/wiki-lib.ts`](visualize/client/wiki-lib.ts.md)
- [`packages/memory-store/ts/repo_map/visualize/graph.ts`](visualize/graph.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ROOT_DIRECTORY`](#interface-ROOT_DIRECTORY) | constant | ×16 | ×35 |  | `packages/memory-store/ts/repo_map/paths.ts:7` |
| [`compareCodeUnits`](#interface-compareCodeUnits) | function | ×13 | ×30 | Orders two strings by their code units: -1, 0 or 1. | `packages/memory-store/ts/repo_map/paths.ts:27-30` |
| [`directoriesAbove`](#interface-directoriesAbove) | function | ×8 | ×9 | `a/b/c.py` -> `.`, `a`, `a/b`. | `packages/memory-store/ts/repo_map/paths.ts:21-24` |
| [`parentDirectoryOf`](#interface-parentDirectoryOf) | function | ×8 | ×23 | `a/b.ts` -> `a`, `b.ts` -> `""`; for a path without a trailing slash. | `packages/memory-store/ts/repo_map/paths.ts:10-12` |
| [`isBelow`](#interface-isBelow) | function | ×5 | ×13 | Whether `path` lies below `directory`: the root holds every path, no directory is below itself. | `packages/memory-store/ts/repo_map/paths.ts:15-18` |

<a id="interface-ROOT_DIRECTORY"></a>

**`ROOT_DIRECTORY`** · `packages/memory-store/ts/repo_map/paths.ts:7` · constant · ×16 files · ×35 uses

```ts
export const ROOT_DIRECTORY: DirectoryPath
```

<a id="interface-compareCodeUnits"></a>

**`compareCodeUnits`** · `packages/memory-store/ts/repo_map/paths.ts:27-30` · function · ×13 files · ×30 uses

```ts
export function compareCodeUnits(left: string, right: string): number
```

Orders two strings by their code units: -1, 0 or 1.

<a id="interface-directoriesAbove"></a>

**`directoriesAbove`** · `packages/memory-store/ts/repo_map/paths.ts:21-24` · function · ×8 files · ×9 uses

```ts
export function directoriesAbove(path: string): string[]
```

`a/b/c.py` -> `.`, `a`, `a/b`.

<a id="interface-parentDirectoryOf"></a>

**`parentDirectoryOf`** · `packages/memory-store/ts/repo_map/paths.ts:10-12` · function · ×8 files · ×23 uses

```ts
export function parentDirectoryOf(path: string): DirectoryPath
```

`a/b.ts` -> `a`, `b.ts` -> `""`; for a path without a trailing slash.

<a id="interface-isBelow"></a>

**`isBelow`** · `packages/memory-store/ts/repo_map/paths.ts:15-18` · function · ×5 files · ×13 uses

```ts
export function isBelow(directory: DirectoryPath, path: string): boolean
```

Whether `path` lies below `directory`: the root holds every path, no directory is below itself.
