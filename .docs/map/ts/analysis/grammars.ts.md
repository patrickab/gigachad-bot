# `ts/analysis/grammars.ts`

Loads the tree-sitter runtime and grammars lazily and shares compiled queries; the only code importing web-tree-sitter.

Importing it loads no WebAssembly; the runtime and each grammar load at first use, once per process. Grammars are found by module resolution from this file so they load when repo-map is a dependency of another project. Queries are compiled once per process and shared because compiling them was most of a file's extraction time.

Consumes:
- web-tree-sitter and tree-sitter-wasms packages

Provides:
- loadGrammar, parse, sharedQuery, packageVersions
- Re-exported tree-sitter types Language, Node, Query, QueryMatch, Tree

Invariants:
- A grammar or package that cannot be loaded is RepoMapError grammar_unavailable
- Callers must delete() the trees parse gives
- Queries from sharedQuery are owned by this module and live for the process; callers never delete() them

State:
- Per-process memo of the runtime init and loaded grammars
- Per-process memo of compiled queries per language and query source

## Directory

- [`ts/analysis/`](../analysis.md)

## Imports

- [`ts/types.ts`](../types.ts.md)

## Imported by

- [`ts/analysis/cache.ts`](cache.ts.md)
- [`ts/analysis/extract.ts`](extract.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Language`](#interface-Language) | re-export | ×1 | ×1 |  | `ts/analysis/grammars.ts:17` |
| [`Node`](#interface-Node) | re-export | ×1 | ×14 |  | `ts/analysis/grammars.ts:17` |
| [`QueryMatch`](#interface-QueryMatch) | re-export | ×1 | ×9 |  | `ts/analysis/grammars.ts:17` |
| [`Tree`](#interface-Tree) | re-export | ×1 | ×1 |  | `ts/analysis/grammars.ts:17` |
| [`loadGrammar`](#interface-loadGrammar) | function | ×1 | ×1 | The grammar `tree-sitter-&lt;grammar>.wasm`, loaded once per process. | `ts/analysis/grammars.ts:33-40` |
| [`packageVersions`](#interface-packageVersions) | function | ×1 | ×1 | The installed versions of the runtime and grammar packages, as a cache key needs them. | `ts/analysis/grammars.ts:28-30` |
| [`parse`](#interface-parse) | function | ×1 | ×1 | The syntax tree of `text`, or null when the runtime gives none. | `ts/analysis/grammars.ts:43-51` |
| [`sharedQuery`](#interface-sharedQuery) | function | ×1 | ×1 | The query `source` compiled against `language`, compiled at its first use and shared by every later caller. | `ts/analysis/grammars.ts:54-66` |
| [`Query`](#interface-Query) | re-export | ×0 | ×0 |  | `ts/analysis/grammars.ts:17` |

<a id="interface-Language"></a>

**`Language`** · `ts/analysis/grammars.ts:17` · re-export · ×1 files · ×1 uses

<a id="interface-Node"></a>

**`Node`** · `ts/analysis/grammars.ts:17` · re-export · ×1 files · ×14 uses

<a id="interface-QueryMatch"></a>

**`QueryMatch`** · `ts/analysis/grammars.ts:17` · re-export · ×1 files · ×9 uses

<a id="interface-Tree"></a>

**`Tree`** · `ts/analysis/grammars.ts:17` · re-export · ×1 files · ×1 uses

<a id="interface-loadGrammar"></a>

**`loadGrammar`** · `ts/analysis/grammars.ts:33-40` · function · ×1 files · ×1 uses

```ts
export function loadGrammar(grammar: string): Promise<Language>
```

The grammar `tree-sitter-<grammar>.wasm`, loaded once per process.

<a id="interface-packageVersions"></a>

**`packageVersions`** · `ts/analysis/grammars.ts:28-30` · function · ×1 files · ×1 uses

```ts
export function packageVersions(): { runtime: string; grammars: string }
```

The installed versions of the runtime and grammar packages, as a cache key needs them.

<a id="interface-parse"></a>

**`parse`** · `ts/analysis/grammars.ts:43-51` · function · ×1 files · ×1 uses

```ts
export function parse(language: Language, text: string): Tree | null
```

The syntax tree of `text`, or null when the runtime gives none.

<a id="interface-sharedQuery"></a>

**`sharedQuery`** · `ts/analysis/grammars.ts:54-66` · function · ×1 files · ×1 uses

```ts
export function sharedQuery(language: Language, source: string): Query
```

The query `source` compiled against `language`, compiled at its first use and shared by every later caller.

<a id="interface-Query"></a>

**`Query`** · `ts/analysis/grammars.ts:17` · re-export · ×0 files · ×0 uses
