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

- [`packages/memory-store/ts/plugin-kit.ts`](../../plugin-kit.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](../types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/analysis/cache.ts`](cache.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/extract.ts`](extract.ts.md)
- [`packages/memory-store/ts/repo_map/test-setups.ts`](../test-setups.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Node`](#interface-Node) | re-export | ×2 | ×19 |  | `packages/memory-store/ts/repo_map/analysis/grammars.ts:13` |
| [`loadGrammar`](#interface-loadGrammar) | function | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/analysis/grammars.ts:27-34` |
| [`parse`](#interface-parse) | function | ×2 | ×3 | The syntax tree of `text`, or null when the runtime gives none. The caller frees it with `delete()`. | `packages/memory-store/ts/repo_map/analysis/grammars.ts:41-56` |
| [`Language`](#interface-Language) | re-export | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/analysis/grammars.ts:13` |
| [`QueryMatch`](#interface-QueryMatch) | re-export | ×1 | ×9 |  | `packages/memory-store/ts/repo_map/analysis/grammars.ts:13` |
| [`Tree`](#interface-Tree) | re-export | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/analysis/grammars.ts:13` |
| [`packageVersions`](#interface-packageVersions) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/analysis/grammars.ts:23-25` |
| [`sharedQuery`](#interface-sharedQuery) | function | ×1 | ×1 | Compiled once and shared by every caller: never free it. | `packages/memory-store/ts/repo_map/analysis/grammars.ts:59-71` |
| [`Query`](#interface-Query) | re-export | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/analysis/grammars.ts:13` |

<a id="interface-Node"></a>

**`Node`** · `packages/memory-store/ts/repo_map/analysis/grammars.ts:13` · re-export · ×2 files · ×19 uses

<a id="interface-loadGrammar"></a>

**`loadGrammar`** · `packages/memory-store/ts/repo_map/analysis/grammars.ts:27-34` · function · ×2 files · ×2 uses

```ts
export function loadGrammar(grammar: string): Promise<Language>
```

<a id="interface-parse"></a>

**`parse`** · `packages/memory-store/ts/repo_map/analysis/grammars.ts:41-56` · function · ×2 files · ×3 uses

```ts
export function parse(language: Language, text: string, parseableText = text): Tree | null
```

The syntax tree of `text`, or null when the runtime gives none. The caller frees it with `delete()`.

The grammar reads `parseableText`, which must be equally long; the nodes still give the text of `text`.

<a id="interface-Language"></a>

**`Language`** · `packages/memory-store/ts/repo_map/analysis/grammars.ts:13` · re-export · ×1 files · ×2 uses

<a id="interface-QueryMatch"></a>

**`QueryMatch`** · `packages/memory-store/ts/repo_map/analysis/grammars.ts:13` · re-export · ×1 files · ×9 uses

<a id="interface-Tree"></a>

**`Tree`** · `packages/memory-store/ts/repo_map/analysis/grammars.ts:13` · re-export · ×1 files · ×2 uses

<a id="interface-packageVersions"></a>

**`packageVersions`** · `packages/memory-store/ts/repo_map/analysis/grammars.ts:23-25` · function · ×1 files · ×1 uses

```ts
export function packageVersions(): { runtime: string; grammars: string }
```

<a id="interface-sharedQuery"></a>

**`sharedQuery`** · `packages/memory-store/ts/repo_map/analysis/grammars.ts:59-71` · function · ×1 files · ×1 uses

```ts
export function sharedQuery(language: Language, source: string): Query
```

Compiled once and shared by every caller: never free it.

<a id="interface-Query"></a>

**`Query`** · `packages/memory-store/ts/repo_map/analysis/grammars.ts:13` · re-export · ×0 files · ×0 uses
