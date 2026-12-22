# `packages/memory-store/ts/repo_map/notes/interfaces.ts`

The interface rows of a repository: every name each file offers, with the files importing it.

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
