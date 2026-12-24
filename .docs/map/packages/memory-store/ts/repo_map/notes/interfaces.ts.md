# `packages/memory-store/ts/repo_map/notes/interfaces.ts`

Works out which names each file offers to others, who imports each one and how often it is used.

It turns the per-file source analyses into the public-interface rows of the map, so a reader sees what depends on a function or type before changing it. Names passed along by another file (re-exports) are followed to the file that really defines them.

Consumes:
- The source analysis of every file: imports, definitions, re-exports and use counts; importers are only complete when all files are passed in

Provides:
- One row per offered name, sorted by path then name, optionally for some files only
- An importer of a re-exported name is counted both at the file it imports from and at the defining file

Invariants:
- Pure: no file access, no git and no parsing
- A file is never listed as its own importer
- Only files of a language with import resolution get rows

Facts:
- A use of a whole module (namespace or side-effect import) gives no row
- An explicit re-export of a name wins over star re-exports, which are tried in statement order only without one
- A re-export search that ends without a definition is not memoised: a cycle can cut it short, so its result depends on where the search started
- An import that resolves to several files credits no names, except members reached through a package binding, which go to the first resolved file exporting them
- An exported name nobody imports keeps a row with use count 0; an imported name without a known definition is kind unknown without a line

## Directory

- [`packages/memory-store/ts/repo_map/notes/`](../notes.md)

## Imports

- [`packages/memory-store/ts/repo_map/analysis/index.ts`](../analysis/index.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/module-lines.ts`](../module-map/module-lines.ts.md)
- [`packages/memory-store/ts/repo_map/notes/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/notes/read.ts`](read.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`interfaceRows`](#interface-interfaceRows) | function | ×1 | ×2 | The rows of every file, sorted by path then name. | `packages/memory-store/ts/repo_map/notes/interfaces.ts:60-66` |

<a id="interface-interfaceRows"></a>

**`interfaceRows`** · `packages/memory-store/ts/repo_map/notes/interfaces.ts:60-66` · function · ×1 files · ×2 uses

```ts
export function interfaceRows(analyses: ReadonlyMap<string, FileAnalysis>, askedPaths?: ReadonlySet<string>): FileInterface[]
```

The rows of every file, sorted by path then name.

- `analyses`: each analysed file of the tree with content -> its analysis; a file absent has no imports and no names
- `askedPaths`: only rows of these files are answered; omitted = every file
