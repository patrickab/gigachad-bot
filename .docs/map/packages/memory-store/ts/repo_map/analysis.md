# `packages/memory-store/ts/repo_map/analysis`

Source code analysis of repo-map: finds what each file defines, what it imports and which files those imports mean.

The map's pages, staleness checks and import graph rest on knowing what a file offers and which files it depends on. This directory derives that from the source text with tree-sitter, a parser library with one grammar per language. A file in a language without rules stays in the map, but without imports and definitions.

A caller hands `index.ts` a batch of file contents. The pool looks each file up in an on-disk cache under the repository's store and parses the rest, on worker threads when there are enough files to pay for them; each result is cached as soon as it is known, except one standing in for a failure. A cache entry counts only for the same content, parser and grammar versions and code of this directory, so a changed extraction never reuses old results. The extraction is the same for every language and takes the differences from the rules in `languages/`. `resolve.ts` then maps the imports as written to files of the repository; this step is never cached, because its answer changes when files appear or vanish. A syntax error, a dead worker or a cache failure does not end the run, but a grammar that cannot load does, as does an extraction error on the calling thread.

## Boundaries

- Internal to repo-map: not part of the package's public entry
- Generic extraction names no language; a language difference belongs in that language's rules
- No parser object reaches a consumer: results are plain data
- Import resolution reads nothing itself: callers ask which config files are needed and pass their content

## Where to change

- Support a new language, or correct how one language's imports and definitions are read: `packages/memory-store/ts/repo_map/analysis/languages`
- Change what is extracted for every language: `packages/memory-store/ts/repo_map/analysis/extract.ts`, `packages/memory-store/ts/repo_map/analysis/types.ts`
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

- [`packages/memory-store/ts/`](../../ts.md)
- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
- [`packages/memory-store/ts/repo_map/notes/`](notes.md)

## Imported by

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
- [`packages/memory-store/ts/repo_map/module-map/`](module-map.md)
- [`packages/memory-store/ts/repo_map/notes/`](notes.md)
- [`packages/memory-store/ts/repo_map/render/`](render.md)
- [`packages/memory-store/ts/repo_map/views/`](views.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`languageOf`](analysis/index.ts.md#interface-languageOf) | function | ×6 | ×7 |  | `packages/memory-store/ts/repo_map/analysis/index.ts:14-18` |
| [`FileAnalysis`](analysis/types.ts.md#interface-FileAnalysis) | re-export | ×5 | ×23 | from packages/memory-store/ts/repo_map/analysis/types.ts | `packages/memory-store/ts/repo_map/analysis/index.ts:12` |
| [`FileAnalysis`](analysis/types.ts.md#interface-FileAnalysis) | interface | ×5 | ×23 |  | `packages/memory-store/ts/repo_map/analysis/types.ts:67-77` |
| [`ImportRecord`](analysis/types.ts.md#interface-ImportRecord) | re-export | ×2 | ×3 | from packages/memory-store/ts/repo_map/analysis/types.ts | `packages/memory-store/ts/repo_map/analysis/index.ts:12` |
| [`ImportRecord`](analysis/types.ts.md#interface-ImportRecord) | interface | ×2 | ×3 | One import statement's reach into one module. | `packages/memory-store/ts/repo_map/analysis/types.ts:21-34` |
| [`LanguageId`](analysis/types.ts.md#interface-LanguageId) | re-export | ×2 | ×2 | from packages/memory-store/ts/repo_map/analysis/types.ts | `packages/memory-store/ts/repo_map/analysis/index.ts:12` |
| [`LanguageId`](analysis/types.ts.md#interface-LanguageId) | type | ×2 | ×2 | e.g. "typescript", "tsx", "python". | `packages/memory-store/ts/repo_map/analysis/types.ts:5` |
| [`NameUse`](analysis/types.ts.md#interface-NameUse) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/analysis/types.ts | `packages/memory-store/ts/repo_map/analysis/index.ts:12` |
| [`NameUse`](analysis/types.ts.md#interface-NameUse) | interface | ×1 | ×1 | How often the file references a name it imports. | `packages/memory-store/ts/repo_map/analysis/types.ts:61-65` |
| [`Node`](analysis/grammars.ts.md#interface-Node) | re-export | ×1 | ×4 |  | `packages/memory-store/ts/repo_map/analysis/grammars.ts:13` |
| [`ParseOutcome`](analysis/types.ts.md#interface-ParseOutcome) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/analysis/types.ts | `packages/memory-store/ts/repo_map/analysis/index.ts:12` |
| [`ParseOutcome`](analysis/types.ts.md#interface-ParseOutcome) | type | ×1 | ×1 | "errors": the tree has error or missing nodes but is still used; "failed": no tree. | `packages/memory-store/ts/repo_map/analysis/types.ts:12` |
| [`ReExport`](analysis/types.ts.md#interface-ReExport) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/analysis/types.ts | `packages/memory-store/ts/repo_map/analysis/index.ts:12` |
| [`ReExport`](analysis/types.ts.md#interface-ReExport) | interface | ×1 | ×1 | A name a file re-exports from another; `name` null = the whole module, `exportedName` null = a star. | `packages/memory-store/ts/repo_map/analysis/types.ts:53-58` |
| [`analyseFiles`](analysis/index.ts.md#interface-analyseFiles) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/analysis/index.ts:22-36` |
| [`configPathsFor`](analysis/resolve.ts.md#interface-configPathsFor) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/analysis/resolve.ts | `packages/memory-store/ts/repo_map/analysis/index.ts:20` |
| [`configPathsFor`](analysis/resolve.ts.md#interface-configPathsFor) | function | ×1 | ×1 | The config files whose content the import resolution of `path` needs. | `packages/memory-store/ts/repo_map/analysis/resolve.ts:8-10` |
| [`dedentedLines`](analysis/languages/comments.ts.md#interface-dedentedLines) | function | ×1 | ×1 | `lines` without trailing whitespace and without the indentation its non-blank lines share. | `packages/memory-store/ts/repo_map/analysis/languages/comments.ts:33-38` |
| [`loadGrammar`](analysis/grammars.ts.md#interface-loadGrammar) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/analysis/grammars.ts:27-34` |
| [`parse`](analysis/grammars.ts.md#interface-parse) | function | ×1 | ×1 | The syntax tree of `text`, or null when the runtime gives none. The caller frees it with `delete()`. | `packages/memory-store/ts/repo_map/analysis/grammars.ts:41-56` |
| [`textWithoutOuterBlankLines`](analysis/languages/comments.ts.md#interface-textWithoutOuterBlankLines) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/analysis/languages/comments.ts:40-42` |
| [`unitFor`](analysis/languages/index.ts.md#interface-unitFor) | function | ×1 | ×2 | By the last extension of `path`; null for an unknown language. | `packages/memory-store/ts/repo_map/analysis/languages/index.ts:20-22` |

**`languageOf`** · `packages/memory-store/ts/repo_map/analysis/index.ts:14-18` · function · ×6 files · ×7 uses

```ts
export function languageOf(path: string): LanguageSupport
```

**`FileAnalysis`** · `packages/memory-store/ts/repo_map/analysis/index.ts:12` · re-export · ×5 files · ×23 uses

Defined in [`packages/memory-store/ts/repo_map/analysis/types.ts`](analysis/types.ts.md#interface-FileAnalysis)

**`FileAnalysis`** · `packages/memory-store/ts/repo_map/analysis/types.ts:67-77` · interface · ×5 files · ×23 uses

```ts
export interface FileAnalysis
```

**`ImportRecord`** · `packages/memory-store/ts/repo_map/analysis/index.ts:12` · re-export · ×2 files · ×3 uses

Defined in [`packages/memory-store/ts/repo_map/analysis/types.ts`](analysis/types.ts.md#interface-ImportRecord)

**`ImportRecord`** · `packages/memory-store/ts/repo_map/analysis/types.ts:21-34` · interface · ×2 files · ×3 uses

```ts
export interface ImportRecord
```

One import statement's reach into one module.

**`LanguageId`** · `packages/memory-store/ts/repo_map/analysis/index.ts:12` · re-export · ×2 files · ×2 uses

Defined in [`packages/memory-store/ts/repo_map/analysis/types.ts`](analysis/types.ts.md#interface-LanguageId)

**`LanguageId`** · `packages/memory-store/ts/repo_map/analysis/types.ts:5` · type · ×2 files · ×2 uses

```ts
export type LanguageId
```

e.g. "typescript", "tsx", "python".

**`NameUse`** · `packages/memory-store/ts/repo_map/analysis/index.ts:12` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/analysis/types.ts`](analysis/types.ts.md#interface-NameUse)

**`NameUse`** · `packages/memory-store/ts/repo_map/analysis/types.ts:61-65` · interface · ×1 files · ×1 uses

```ts
export interface NameUse
```

How often the file references a name it imports.

**`Node`** · `packages/memory-store/ts/repo_map/analysis/grammars.ts:13` · re-export · ×1 files · ×4 uses

**`ParseOutcome`** · `packages/memory-store/ts/repo_map/analysis/index.ts:12` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/analysis/types.ts`](analysis/types.ts.md#interface-ParseOutcome)

**`ParseOutcome`** · `packages/memory-store/ts/repo_map/analysis/types.ts:12` · type · ×1 files · ×1 uses

```ts
export type ParseOutcome
```

"errors": the tree has error or missing nodes but is still used; "failed": no tree.

**`ReExport`** · `packages/memory-store/ts/repo_map/analysis/index.ts:12` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/analysis/types.ts`](analysis/types.ts.md#interface-ReExport)

**`ReExport`** · `packages/memory-store/ts/repo_map/analysis/types.ts:53-58` · interface · ×1 files · ×1 uses

```ts
export interface ReExport
```

A name a file re-exports from another; `name` null = the whole module, `exportedName` null = a star.

**`analyseFiles`** · `packages/memory-store/ts/repo_map/analysis/index.ts:22-36` · function · ×1 files · ×1 uses

```ts
export async function analyseFiles(inputs: readonly AnalysisInput[], context: AnalysisContext): Promise<Map<string, FileAnalysis>>
```

**`configPathsFor`** · `packages/memory-store/ts/repo_map/analysis/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/analysis/resolve.ts`](analysis/resolve.ts.md#interface-configPathsFor)

**`configPathsFor`** · `packages/memory-store/ts/repo_map/analysis/resolve.ts:8-10` · function · ×1 files · ×1 uses

```ts
export function configPathsFor(path: string, files: ReadonlySet<string>): string[]
```

The config files whose content the import resolution of `path` needs.

**`dedentedLines`** · `packages/memory-store/ts/repo_map/analysis/languages/comments.ts:33-38` · function · ×1 files · ×1 uses

```ts
export function dedentedLines(lines: readonly string[]): string[]
```

`lines` without trailing whitespace and without the indentation its non-blank lines share.

**`loadGrammar`** · `packages/memory-store/ts/repo_map/analysis/grammars.ts:27-34` · function · ×1 files · ×1 uses

```ts
export function loadGrammar(grammar: string): Promise<Language>
```

**`parse`** · `packages/memory-store/ts/repo_map/analysis/grammars.ts:41-56` · function · ×1 files · ×1 uses

```ts
export function parse(language: Language, text: string, parseableText = text): Tree | null
```

The syntax tree of `text`, or null when the runtime gives none. The caller frees it with `delete()`.

The grammar reads `parseableText`, which must be equally long; the nodes still give the text of `text`.

**`textWithoutOuterBlankLines`** · `packages/memory-store/ts/repo_map/analysis/languages/comments.ts:40-42` · function · ×1 files · ×1 uses

```ts
export function textWithoutOuterBlankLines(lines: readonly string[]): string
```

**`unitFor`** · `packages/memory-store/ts/repo_map/analysis/languages/index.ts:20-22` · function · ×1 files · ×2 uses

```ts
export function unitFor(path: string): LanguageUnit | null
```

By the last extension of `path`; null for an unknown language.
