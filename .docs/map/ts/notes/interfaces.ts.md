# `ts/notes/interfaces.ts`

Computes the interface rows: every name a file offers together with the files that import it and how often.

Pure over the analyses of the tree: no I/O, git or parsing. Re-exports are followed to the defining file so importers count for both the file imported from and the definer.

Consumes:
- FileAnalysis of ts/analysis
- paragraphLine (ts/module-map/module-lines.ts)

Provides:
- interfaceRows(analyses, askedPaths?) -> FileInterface[] sorted by path then name

Invariants:
- Only files whose language has import resolution have rows
- A file is never its own importer; importedBy may be empty
- An import naming nothing (namespace, side effect, star) gives no row
- A handed-on name gets a `re-export` row naming the defining file; cycles end the search unresolved
- An explicit re-export wins over star re-exports
- Use counts add up several bindings of one name by one importer
- Member uses via a package binding are credited to the first resolved file exporting that member

## Directory

- [`ts/notes/`](../notes.md)

## Imports

- [`ts/analysis/index.ts`](../analysis/index.ts.md)
- [`ts/module-map/module-lines.ts`](../module-map/module-lines.ts.md)
- [`ts/notes/types.ts`](types.ts.md)

## Imported by

- [`ts/notes/read.ts`](read.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`interfaceRows`](#interface-interfaceRows) | function | ×1 | ×2 | The rows of every file, sorted by path then name. | `ts/notes/interfaces.ts:60-66` |

<a id="interface-interfaceRows"></a>

**`interfaceRows`** · `ts/notes/interfaces.ts:60-66` · function · ×1 files · ×2 uses

```ts
export function interfaceRows(analyses: ReadonlyMap<string, FileAnalysis>, askedPaths?: ReadonlySet<string>): FileInterface[]
```

The rows of every file, sorted by path then name.

- `analyses`: each analysed file of the tree with content -> its analysis; a file absent has no imports and no names
- `askedPaths`: only rows of these files are answered; omitted = every file
