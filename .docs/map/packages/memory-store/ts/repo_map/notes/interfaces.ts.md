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
- Only files of a language with a grammar get rows

Facts:
- A use of a whole module (namespace or side-effect import) gives no row
- An explicit re-export of a name wins over star re-exports, which are tried in statement order only without one
- A re-export search that ends without a definition is not memoised: a cycle can cut it short, so its result depends on where the search started
- The analysis resolves an import to one file at most; members a Rust file reaches through a module binding are credited to that file when it exports them
- An exported name nobody imports keeps a row with use count 0; an imported name without a known definition is kind unknown without a line

## Directory

- [`packages/memory-store/ts/repo_map/notes/`](../notes.md)

## Imports

- [`packages/memory-store/ts/repo_map/analysis/index.ts`](../analysis/index.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/module-lines.ts`](../module-map/module-lines.ts.md)
- [`packages/memory-store/ts/repo_map/notes/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/paths.ts`](../paths.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/notes/read.ts`](read.ts.md)
- [`packages/memory-store/ts/repo_map/usage.ts`](../usage.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`interfaceRows`](#interface-interfaceRows) | function | ×2 | ×3 | The rows of `askedPaths`, by default of every file, sorted by path then name; `analyses` holds the whole tree, whose… | `packages/memory-store/ts/repo_map/notes/interfaces.ts:34-40` |

<a id="interface-interfaceRows"></a>

**`interfaceRows`** · `packages/memory-store/ts/repo_map/notes/interfaces.ts:34-40` · function · ×2 files · ×3 uses

```ts
export function interfaceRows(analyses: ReadonlyMap<string, FileAnalysis>, askedPaths?: ReadonlySet<string>): FileInterface[]
```

The rows of `askedPaths`, by default of every file, sorted by path then name; `analyses` holds the whole tree, whose files are the importers.
