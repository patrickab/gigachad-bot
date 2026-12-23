# `packages/memory-store/ts/repo_map/analysis`

?

## Parent

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Contents

| Name                                     | Description |
| ---------------------------------------- | --- |
| [`fixtures/`](analysis/fixtures.md)      | ? |
| [`languages/`](analysis/languages.md)    | ? |
| [`cache.ts`](analysis/cache.ts.md)       | Content-keyed parse cache of tree-sitter extractions under the store's .repo-map-cache directory. |
| [`extract.ts`](analysis/extract.ts.md)   | The per-file pass: text + language unit -> extraction. The only code that holds a syntax tree. |
| [`grammars.ts`](analysis/grammars.ts.md) | The tree-sitter runtime and its grammars: the only code that imports web-tree-sitter and locates tree-sitter-wasms. |
| [`index.ts`](analysis/index.ts.md)       | The source analysis of repo-map (contract repo-map-source-analysis): language support, imports resolved to files,… |
| [`pool.ts`](analysis/pool.ts.md)         | Extraction of a read's files on worker threads (contract parallel-parse): the files the parse cache lacks are extracted… |
| [`resolve.ts`](analysis/resolve.ts.md)   | Resolution: extraction + path + context -> FileAnalysis. Runs on every call; reads nothing but its arguments. |
| [`types.ts`](analysis/types.ts.md)       | The shapes of repo-map's source analysis (contract repo-map-source-analysis): what ts/analysis/index.ts answers per… |
| [`worker.ts`](analysis/worker.ts.md)     | Entry of a parse worker started by ./pool.ts: extracts each file sent to it with ./extract.ts, the language unit found… |

## Imports from

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
- [`packages/memory-store/ts/repo_map/notes/`](notes.md)

## Imported by

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
- [`packages/memory-store/ts/repo_map/module-map/`](module-map.md)
- [`packages/memory-store/ts/repo_map/notes/`](notes.md)
- [`packages/memory-store/ts/repo_map/render/`](render.md)
- [`packages/memory-store/ts/repo_map/visualize/`](visualize.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`languageOf`](analysis/index.ts.md#interface-languageOf) | function | ×4 | ×5 |  | `packages/memory-store/ts/repo_map/analysis/index.ts:22-24` |
| [`directoriesAbove`](analysis/languages/unit.ts.md#interface-directoriesAbove) | function | ×3 | ×3 | `a/b/c.py` -> `.`, `a`, `a/b`. | `packages/memory-store/ts/repo_map/analysis/languages/unit.ts:77-80` |
| [`FileAnalysis`](analysis/types.ts.md#interface-FileAnalysis) | re-export | ×2 | ×9 | from packages/memory-store/ts/repo_map/analysis/types.ts | `packages/memory-store/ts/repo_map/analysis/index.ts:20` |
| [`FileAnalysis`](analysis/types.ts.md#interface-FileAnalysis) | interface | ×2 | ×9 |  | `packages/memory-store/ts/repo_map/analysis/types.ts:88-101` |
| [`CACHE_DIRECTORY`](analysis/cache.ts.md#interface-CACHE_DIRECTORY) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/analysis/cache.ts:42` |
| [`LanguageId`](analysis/types.ts.md#interface-LanguageId) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/analysis/types.ts | `packages/memory-store/ts/repo_map/analysis/index.ts:20` |
| [`LanguageId`](analysis/types.ts.md#interface-LanguageId) | type | ×1 | ×1 | Id of a language unit, e.g. "typescript", "tsx", "javascript", "jsx", "python", "rust". | `packages/memory-store/ts/repo_map/analysis/types.ts:10` |
| [`NameUse`](analysis/types.ts.md#interface-NameUse) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/analysis/types.ts | `packages/memory-store/ts/repo_map/analysis/index.ts:20` |
| [`NameUse`](analysis/types.ts.md#interface-NameUse) | interface | ×1 | ×1 | How often the file references the local binding of a name an import statement takes. | `packages/memory-store/ts/repo_map/analysis/types.ts:82-86` |
| [`ParseOutcome`](analysis/types.ts.md#interface-ParseOutcome) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/analysis/types.ts | `packages/memory-store/ts/repo_map/analysis/index.ts:20` |
| [`ParseOutcome`](analysis/types.ts.md#interface-ParseOutcome) | type | ×1 | ×1 | How the file's text parsed. "errors": a tree with error or missing nodes, still used; "failed": no tree. | `packages/memory-store/ts/repo_map/analysis/types.ts:25` |
| [`analyseFiles`](analysis/index.ts.md#interface-analyseFiles) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/analysis/index.ts:28-42` |
| [`configPathsFor`](analysis/resolve.ts.md#interface-configPathsFor) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/analysis/resolve.ts | `packages/memory-store/ts/repo_map/analysis/index.ts:26` |
| [`configPathsFor`](analysis/resolve.ts.md#interface-configPathsFor) | function | ×1 | ×1 | The config files whose content the import resolution of `path` needs. | `packages/memory-store/ts/repo_map/analysis/resolve.ts:26-28` |

**`languageOf`** · `packages/memory-store/ts/repo_map/analysis/index.ts:22-24` · function · ×4 files · ×5 uses

```ts
export function languageOf(path: string): LanguageSupport
```

**`directoriesAbove`** · `packages/memory-store/ts/repo_map/analysis/languages/unit.ts:77-80` · function · ×3 files · ×3 uses

```ts
export function directoriesAbove(path: string): string[]
```

`a/b/c.py` -> `.`, `a`, `a/b`.

**`FileAnalysis`** · `packages/memory-store/ts/repo_map/analysis/index.ts:20` · re-export · ×2 files · ×9 uses

Defined in [`packages/memory-store/ts/repo_map/analysis/types.ts`](analysis/types.ts.md#interface-FileAnalysis)

**`FileAnalysis`** · `packages/memory-store/ts/repo_map/analysis/types.ts:88-101` · interface · ×2 files · ×9 uses

```ts
export interface FileAnalysis
```

**`CACHE_DIRECTORY`** · `packages/memory-store/ts/repo_map/analysis/cache.ts:42` · constant · ×1 files · ×1 uses

```ts
export const CACHE_DIRECTORY
```

**`LanguageId`** · `packages/memory-store/ts/repo_map/analysis/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/analysis/types.ts`](analysis/types.ts.md#interface-LanguageId)

**`LanguageId`** · `packages/memory-store/ts/repo_map/analysis/types.ts:10` · type · ×1 files · ×1 uses

```ts
export type LanguageId
```

Id of a language unit, e.g. "typescript", "tsx", "javascript", "jsx", "python", "rust".

**`NameUse`** · `packages/memory-store/ts/repo_map/analysis/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/analysis/types.ts`](analysis/types.ts.md#interface-NameUse)

**`NameUse`** · `packages/memory-store/ts/repo_map/analysis/types.ts:82-86` · interface · ×1 files · ×1 uses

```ts
export interface NameUse
```

How often the file references the local binding of a name an import statement takes.

**`ParseOutcome`** · `packages/memory-store/ts/repo_map/analysis/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/analysis/types.ts`](analysis/types.ts.md#interface-ParseOutcome)

**`ParseOutcome`** · `packages/memory-store/ts/repo_map/analysis/types.ts:25` · type · ×1 files · ×1 uses

```ts
export type ParseOutcome
```

How the file's text parsed. "errors": a tree with error or missing nodes, still used; "failed": no tree.

**`analyseFiles`** · `packages/memory-store/ts/repo_map/analysis/index.ts:28-42` · function · ×1 files · ×1 uses

```ts
export async function analyseFiles(inputs: readonly AnalysisInput[], context: AnalysisContext): Promise<Map<string, FileAnalysis>>
```

**`configPathsFor`** · `packages/memory-store/ts/repo_map/analysis/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/analysis/resolve.ts`](analysis/resolve.ts.md#interface-configPathsFor)

**`configPathsFor`** · `packages/memory-store/ts/repo_map/analysis/resolve.ts:26-28` · function · ×1 files · ×1 uses

```ts
export function configPathsFor(path: string, files: ReadonlySet<string>): string[]
```

The config files whose content the import resolution of `path` needs.
