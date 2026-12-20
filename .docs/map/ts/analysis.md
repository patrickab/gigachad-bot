# `ts/analysis`

Parses source files into definitions, resolved imports, re-exports and name uses, with a disk cache of parse results.

Per file, extraction (tree-sitter, cacheable by content) is separate from resolution (against the repository's files, run on every call), so a cached extraction stays correct when other files change. The files the cache lacks are extracted on worker threads when there are enough of them, else on the calling thread; resolution and cache writes always run on the calling thread. Consumers get plain data and never a tree-sitter object.

## Boundaries

- Only grammars.ts imports web-tree-sitter; only extract.ts holds a syntax tree
- The worker pool knows no language or parser; it extracts through extract.ts
- Internal to repo-map; used by notes and render

## Parent

- [`ts/`](../ts.md)

## Contents

| Name                                     | Description |
| ---------------------------------------- | --- |
| [`languages/`](analysis/languages.md)    | Per-language units (queries, export rules, doc comments, import resolution) for Python, Rust, TypeScript/JavaScript. |
| [`cache.ts`](analysis/cache.ts.md)       | Disk cache of per-file parse extractions, keyed by content, so unchanged files are not parsed again. |
| [`extract.ts`](analysis/extract.ts.md)   | Turns a file's text and its language unit into an extraction of definitions, imports and name uses. |
| [`grammars.ts`](analysis/grammars.ts.md) | Loads the tree-sitter runtime and grammars lazily and shares compiled queries; the only code importing web-tree-sitter. |
| [`index.ts`](analysis/index.ts.md)       | Entry of source analysis: answers per file its definitions, resolved imports, re-exports and name uses. |
| [`pool.ts`](analysis/pool.ts.md)         | Extraction of a read's files on worker threads (contract parallel-parse): the files the parse cache lacks are extracted… |
| [`resolve.ts`](analysis/resolve.ts.md)   | Resolves an extraction's imports against the repository's files, producing the final per-file analysis. |
| [`types.ts`](analysis/types.ts.md)       | Plain-data shapes of source analysis: language support, definitions, import records, re-exports and name uses. |
| [`worker.ts`](analysis/worker.ts.md)     | Entry of a parse worker started by ./pool.ts: extracts each file sent to it with ./extract.ts, the language unit found… |

## Imports from

- [`ts/`](../ts.md)
- [`ts/notes/`](notes.md)

## Imported by

- [`ts/`](../ts.md)
- [`ts/notes/`](notes.md)
- [`ts/render/`](render.md)
- [`ts/visualize/`](visualize.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`languageOf`](analysis/index.ts.md#interface-languageOf) | function | ×4 | ×4 |  | `ts/analysis/index.ts:22-24` |
| [`FileAnalysis`](analysis/types.ts.md#interface-FileAnalysis) | re-export | ×2 | ×9 | from ts/analysis/types.ts | `ts/analysis/index.ts:20` |
| [`FileAnalysis`](analysis/types.ts.md#interface-FileAnalysis) | interface | ×2 | ×9 |  | `ts/analysis/types.ts:88-101` |
| [`CACHE_DIRECTORY`](analysis/cache.ts.md#interface-CACHE_DIRECTORY) | constant | ×1 | ×1 |  | `ts/analysis/cache.ts:43` |
| [`LanguageId`](analysis/types.ts.md#interface-LanguageId) | re-export | ×1 | ×1 | from ts/analysis/types.ts | `ts/analysis/index.ts:20` |
| [`LanguageId`](analysis/types.ts.md#interface-LanguageId) | type | ×1 | ×1 | Id of a language unit, e.g. "typescript", "tsx", "javascript", "jsx", "python", "rust". | `ts/analysis/types.ts:10` |
| [`NameUse`](analysis/types.ts.md#interface-NameUse) | re-export | ×1 | ×1 | from ts/analysis/types.ts | `ts/analysis/index.ts:20` |
| [`NameUse`](analysis/types.ts.md#interface-NameUse) | interface | ×1 | ×1 | How often the file references the local binding of a name an import statement takes. | `ts/analysis/types.ts:82-86` |
| [`ParseOutcome`](analysis/types.ts.md#interface-ParseOutcome) | re-export | ×1 | ×1 | from ts/analysis/types.ts | `ts/analysis/index.ts:20` |
| [`ParseOutcome`](analysis/types.ts.md#interface-ParseOutcome) | type | ×1 | ×1 | How the file's text parsed. "errors": a tree with error or missing nodes, still used; "failed": no tree. | `ts/analysis/types.ts:25` |
| [`analyseFiles`](analysis/index.ts.md#interface-analyseFiles) | function | ×1 | ×1 |  | `ts/analysis/index.ts:28-42` |
| [`configPathsFor`](analysis/resolve.ts.md#interface-configPathsFor) | re-export | ×1 | ×1 | from ts/analysis/resolve.ts | `ts/analysis/index.ts:26` |
| [`configPathsFor`](analysis/resolve.ts.md#interface-configPathsFor) | function | ×1 | ×1 | The config files whose content the import resolution of `path` needs. | `ts/analysis/resolve.ts:26-28` |

**`languageOf`** · `ts/analysis/index.ts:22-24` · function · ×4 files · ×4 uses

```ts
export function languageOf(path: string): LanguageSupport
```

**`FileAnalysis`** · `ts/analysis/index.ts:20` · re-export · ×2 files · ×9 uses

Defined in [`ts/analysis/types.ts`](analysis/types.ts.md#interface-FileAnalysis)

**`FileAnalysis`** · `ts/analysis/types.ts:88-101` · interface · ×2 files · ×9 uses

```ts
export interface FileAnalysis
```

**`CACHE_DIRECTORY`** · `ts/analysis/cache.ts:43` · constant · ×1 files · ×1 uses

```ts
export const CACHE_DIRECTORY
```

**`LanguageId`** · `ts/analysis/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`ts/analysis/types.ts`](analysis/types.ts.md#interface-LanguageId)

**`LanguageId`** · `ts/analysis/types.ts:10` · type · ×1 files · ×1 uses

```ts
export type LanguageId
```

Id of a language unit, e.g. "typescript", "tsx", "javascript", "jsx", "python", "rust".

**`NameUse`** · `ts/analysis/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`ts/analysis/types.ts`](analysis/types.ts.md#interface-NameUse)

**`NameUse`** · `ts/analysis/types.ts:82-86` · interface · ×1 files · ×1 uses

```ts
export interface NameUse
```

How often the file references the local binding of a name an import statement takes.

**`ParseOutcome`** · `ts/analysis/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`ts/analysis/types.ts`](analysis/types.ts.md#interface-ParseOutcome)

**`ParseOutcome`** · `ts/analysis/types.ts:25` · type · ×1 files · ×1 uses

```ts
export type ParseOutcome
```

How the file's text parsed. "errors": a tree with error or missing nodes, still used; "failed": no tree.

**`analyseFiles`** · `ts/analysis/index.ts:28-42` · function · ×1 files · ×1 uses

```ts
export async function analyseFiles(inputs: readonly AnalysisInput[], context: AnalysisContext): Promise<Map<string, FileAnalysis>>
```

**`configPathsFor`** · `ts/analysis/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`ts/analysis/resolve.ts`](analysis/resolve.ts.md#interface-configPathsFor)

**`configPathsFor`** · `ts/analysis/resolve.ts:26-28` · function · ×1 files · ×1 uses

```ts
export function configPathsFor(path: string, files: ReadonlySet<string>): string[]
```

The config files whose content the import resolution of `path` needs.
