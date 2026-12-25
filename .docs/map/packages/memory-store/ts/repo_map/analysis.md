# `packages/memory-store/ts/repo_map/analysis`

Source code analysis of repo-map: finds what each file defines, what it imports and which files those imports mean.

The map's pages, staleness checks and import graph rest on knowing what a file offers and which files it depends on. This directory derives that from the source text with tree-sitter, a parser library with one grammar per language. A file in a language without rules stays in the map, but without imports and definitions.

A caller hands `index.ts` a batch of file contents. The pool looks each file up in an on-disk cache under the repository's store and parses the rest, on worker threads when there are enough files to pay for them; each result is cached as soon as it is known, except one standing in for a failure. The extraction is the same for every language and takes the differences from the rules in `languages/`. `resolve.ts` then maps the imports as written to files of the repository; this step is never cached, because its answer changes when files appear or vanish. A syntax error, a dead worker or a cache failure does not end the run, but a grammar that cannot load does, as does an extraction error on the calling thread.

## Boundaries

- Internal to repo-map: not part of the package's public entry
- Generic extraction names no language; a language difference belongs in that language's rules
- No parser object reaches a consumer: results are plain data
- Import resolution reads nothing itself: callers ask which config files are needed and pass their content

## Where to change

- Support a new language, or correct how one language's imports and definitions are read, which needs a bump of that language's version: `packages/memory-store/ts/repo_map/analysis/languages`
- Change what is extracted for every language, which needs a bump of the core extraction version in the cache: `packages/memory-store/ts/repo_map/analysis/cache.ts`, `packages/memory-store/ts/repo_map/analysis/extract.ts`, `packages/memory-store/ts/repo_map/analysis/types.ts`
- Tune how many threads parse and from how many files on: `packages/memory-store/ts/repo_map/analysis/pool.ts`

## Parent

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Contents

| Name                                     | Description |
| ---------------------------------------- | --- |
| [`languages/`](analysis/languages.md)    | Per-language rules by which repo-map finds definitions, imports and doc comments in Python, Rust and TypeScript. |
| [`cache.ts`](analysis/cache.ts.md)       | On-disk cache of what parsing a source file yielded, so an unchanged file is not parsed again while its entry is kept. |
| [`extract.ts`](analysis/extract.ts.md)   | Parses one source file and lifts out its definitions, imports and how often each imported name is used. |
| [`grammars.ts`](analysis/grammars.ts.md) | Loads the tree-sitter parser and its language grammars, and hands out syntax trees and compiled queries. |
| [`index.ts`](analysis/index.ts.md)       | Front door of source analysis: turns file contents into each file's imports, definitions and parse outcome. |
| [`pool.ts`](analysis/pool.ts.md)         | Spreads the parsing of many files over worker threads, falling back to the calling thread. |
| [`resolve.ts`](analysis/resolve.ts.md)   | Maps the imports found in a file to files of the repository and builds the file's final analysis. |
| [`types.ts`](analysis/types.ts.md)       | Defines the data shapes in which source analysis reports a file's imports, definitions and uses. |
| [`worker.ts`](analysis/worker.ts.md)     | The program each parsing worker thread runs: it parses the files the pool sends and returns the results. |

## Entry points

- [`packages/memory-store/ts/repo_map/analysis/worker.ts`](analysis/worker.ts.md) — Parse worker thread, started by the worker pool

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
| [`directoriesAbove`](analysis/languages/unit.ts.md#interface-directoriesAbove) | function | ×3 | ×3 | `a/b/c.py` -> `.`, `a`, `a/b`. | `packages/memory-store/ts/repo_map/analysis/languages/unit.ts:78-81` |
| [`FileAnalysis`](analysis/types.ts.md#interface-FileAnalysis) | re-export | ×2 | ×9 | from packages/memory-store/ts/repo_map/analysis/types.ts | `packages/memory-store/ts/repo_map/analysis/index.ts:20` |
| [`FileAnalysis`](analysis/types.ts.md#interface-FileAnalysis) | interface | ×2 | ×9 |  | `packages/memory-store/ts/repo_map/analysis/types.ts:83-96` |
| [`CACHE_DIRECTORY`](analysis/cache.ts.md#interface-CACHE_DIRECTORY) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/analysis/cache.ts:42` |
| [`LanguageId`](analysis/types.ts.md#interface-LanguageId) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/analysis/types.ts | `packages/memory-store/ts/repo_map/analysis/index.ts:20` |
| [`LanguageId`](analysis/types.ts.md#interface-LanguageId) | type | ×1 | ×1 | Id of a language unit, e.g. "typescript", "tsx", "javascript", "jsx", "python", "rust". | `packages/memory-store/ts/repo_map/analysis/types.ts:10` |
| [`NameUse`](analysis/types.ts.md#interface-NameUse) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/analysis/types.ts | `packages/memory-store/ts/repo_map/analysis/index.ts:20` |
| [`NameUse`](analysis/types.ts.md#interface-NameUse) | interface | ×1 | ×1 | How often the file references the local binding of a name an import statement takes. | `packages/memory-store/ts/repo_map/analysis/types.ts:77-81` |
| [`ParseOutcome`](analysis/types.ts.md#interface-ParseOutcome) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/analysis/types.ts | `packages/memory-store/ts/repo_map/analysis/index.ts:20` |
| [`ParseOutcome`](analysis/types.ts.md#interface-ParseOutcome) | type | ×1 | ×1 | How the file's text parsed. "errors": a tree with error or missing nodes, still used; "failed": no tree. | `packages/memory-store/ts/repo_map/analysis/types.ts:25` |
| [`analyseFiles`](analysis/index.ts.md#interface-analyseFiles) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/analysis/index.ts:28-42` |
| [`configPathsFor`](analysis/resolve.ts.md#interface-configPathsFor) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/analysis/resolve.ts | `packages/memory-store/ts/repo_map/analysis/index.ts:26` |
| [`configPathsFor`](analysis/resolve.ts.md#interface-configPathsFor) | function | ×1 | ×1 | The config files whose content the import resolution of `path` needs. | `packages/memory-store/ts/repo_map/analysis/resolve.ts:26-28` |

**`languageOf`** · `packages/memory-store/ts/repo_map/analysis/index.ts:22-24` · function · ×4 files · ×5 uses

```ts
export function languageOf(path: string): LanguageSupport
```

**`directoriesAbove`** · `packages/memory-store/ts/repo_map/analysis/languages/unit.ts:78-81` · function · ×3 files · ×3 uses

```ts
export function directoriesAbove(path: string): string[]
```

`a/b/c.py` -> `.`, `a`, `a/b`.

**`FileAnalysis`** · `packages/memory-store/ts/repo_map/analysis/index.ts:20` · re-export · ×2 files · ×9 uses

Defined in [`packages/memory-store/ts/repo_map/analysis/types.ts`](analysis/types.ts.md#interface-FileAnalysis)

**`FileAnalysis`** · `packages/memory-store/ts/repo_map/analysis/types.ts:83-96` · interface · ×2 files · ×9 uses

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

**`NameUse`** · `packages/memory-store/ts/repo_map/analysis/types.ts:77-81` · interface · ×1 files · ×1 uses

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
