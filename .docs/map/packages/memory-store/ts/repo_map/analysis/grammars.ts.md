# `packages/memory-store/ts/repo_map/analysis/grammars.ts`

Loads the tree-sitter parser and its language grammars, and hands out syntax trees and compiled queries.

The single place that touches the parser library and finds its WebAssembly files, so the rest of the analysis stays independent of how they are packaged. The WebAssembly loads at first use, which keeps commands that parse nothing cheap.

Consumes:
- The installed packages `web-tree-sitter` (runtime) and `@vscode/tree-sitter-wasm` (one wasm file per grammar)

Provides:
- Grammars and queries loaded or compiled once per thread
- The installed package versions the parse cache keys its entries by
- A tree parsed from a stand-in text of the same length whose nodes give the original text

Invariants:
- Callers free every tree they get
- Callers never free a query: all callers on a thread share it for the life of the thread
- Packages are resolved from this file's location, so they are found when repo-map is a dependency of another project

State:
- Per thread: the runtime's initialisation, loaded grammars, and compiled queries per grammar

Facts:
- The original text reaches the nodes because the tree reads their text through the callback it was parsed with; parsing the stand-in as a plain string would show it in names and query predicates
- Query compilation dominates a file's extraction time, so compiling per file would make reads far slower
- A grammar that cannot load raises `grammar_unavailable`, an install defect; a grammar's failed load is forgotten, so a later call tries again, but a failed start of the runtime is kept and fails later calls too
- Each worker thread loads and compiles its own copies

## Directory

- [`packages/memory-store/ts/repo_map/analysis/`](../analysis.md)

## Imports

- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/analysis/cache.ts`](cache.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/extract.ts`](extract.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Language`](#interface-Language) | re-export | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/analysis/grammars.ts:17` |
| [`Node`](#interface-Node) | re-export | ×1 | ×15 |  | `packages/memory-store/ts/repo_map/analysis/grammars.ts:17` |
| [`QueryMatch`](#interface-QueryMatch) | re-export | ×1 | ×9 |  | `packages/memory-store/ts/repo_map/analysis/grammars.ts:17` |
| [`Tree`](#interface-Tree) | re-export | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/analysis/grammars.ts:17` |
| [`loadGrammar`](#interface-loadGrammar) | function | ×1 | ×1 | The grammar `tree-sitter-&lt;grammar>.wasm`, loaded once per process. | `packages/memory-store/ts/repo_map/analysis/grammars.ts:33-40` |
| [`packageVersions`](#interface-packageVersions) | function | ×1 | ×1 | The installed versions of the runtime and grammar packages, as a cache key needs them. | `packages/memory-store/ts/repo_map/analysis/grammars.ts:28-30` |
| [`parse`](#interface-parse) | function | ×1 | ×2 | The syntax tree of `text`, or null when the runtime gives none. | `packages/memory-store/ts/repo_map/analysis/grammars.ts:48-63` |
| [`sharedQuery`](#interface-sharedQuery) | function | ×1 | ×1 | The query `source` compiled against `language`, compiled at its first use and shared by every later caller. | `packages/memory-store/ts/repo_map/analysis/grammars.ts:66-78` |
| [`Query`](#interface-Query) | re-export | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/analysis/grammars.ts:17` |

<a id="interface-Language"></a>

**`Language`** · `packages/memory-store/ts/repo_map/analysis/grammars.ts:17` · re-export · ×1 files · ×2 uses

<a id="interface-Node"></a>

**`Node`** · `packages/memory-store/ts/repo_map/analysis/grammars.ts:17` · re-export · ×1 files · ×15 uses

<a id="interface-QueryMatch"></a>

**`QueryMatch`** · `packages/memory-store/ts/repo_map/analysis/grammars.ts:17` · re-export · ×1 files · ×9 uses

<a id="interface-Tree"></a>

**`Tree`** · `packages/memory-store/ts/repo_map/analysis/grammars.ts:17` · re-export · ×1 files · ×2 uses

<a id="interface-loadGrammar"></a>

**`loadGrammar`** · `packages/memory-store/ts/repo_map/analysis/grammars.ts:33-40` · function · ×1 files · ×1 uses

```ts
export function loadGrammar(grammar: string): Promise<Language>
```

The grammar `tree-sitter-<grammar>.wasm`, loaded once per process.

<a id="interface-packageVersions"></a>

**`packageVersions`** · `packages/memory-store/ts/repo_map/analysis/grammars.ts:28-30` · function · ×1 files · ×1 uses

```ts
export function packageVersions(): { runtime: string; grammars: string }
```

The installed versions of the runtime and grammar packages, as a cache key needs them.

<a id="interface-parse"></a>

**`parse`** · `packages/memory-store/ts/repo_map/analysis/grammars.ts:48-63` · function · ×1 files · ×2 uses

```ts
export function parse(language: Language, text: string, parseableText = text): Tree | null
```

The syntax tree of `text`, or null when the runtime gives none.

`parseableText` is what the grammar reads in place of `text`, equally long so that positions hold for both; the nodes
of the tree still give the text of `text`.

<a id="interface-sharedQuery"></a>

**`sharedQuery`** · `packages/memory-store/ts/repo_map/analysis/grammars.ts:66-78` · function · ×1 files · ×1 uses

```ts
export function sharedQuery(language: Language, source: string): Query
```

The query `source` compiled against `language`, compiled at its first use and shared by every later caller.

<a id="interface-Query"></a>

**`Query`** · `packages/memory-store/ts/repo_map/analysis/grammars.ts:17` · re-export · ×0 files · ×0 uses
