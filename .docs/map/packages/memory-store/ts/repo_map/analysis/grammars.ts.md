# `packages/memory-store/ts/repo_map/analysis/grammars.ts`

The tree-sitter runtime and its grammars: the only code that imports web-tree-sitter and locates tree-sitter-wasms.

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
| [`Language`](#interface-Language) | re-export | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/analysis/grammars.ts:17` |
| [`Node`](#interface-Node) | re-export | ×1 | ×14 |  | `packages/memory-store/ts/repo_map/analysis/grammars.ts:17` |
| [`QueryMatch`](#interface-QueryMatch) | re-export | ×1 | ×9 |  | `packages/memory-store/ts/repo_map/analysis/grammars.ts:17` |
| [`Tree`](#interface-Tree) | re-export | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/analysis/grammars.ts:17` |
| [`loadGrammar`](#interface-loadGrammar) | function | ×1 | ×1 | The grammar `tree-sitter-&lt;grammar>.wasm`, loaded once per process. | `packages/memory-store/ts/repo_map/analysis/grammars.ts:33-40` |
| [`packageVersions`](#interface-packageVersions) | function | ×1 | ×1 | The installed versions of the runtime and grammar packages, as a cache key needs them. | `packages/memory-store/ts/repo_map/analysis/grammars.ts:28-30` |
| [`parse`](#interface-parse) | function | ×1 | ×1 | The syntax tree of `text`, or null when the runtime gives none. | `packages/memory-store/ts/repo_map/analysis/grammars.ts:43-51` |
| [`sharedQuery`](#interface-sharedQuery) | function | ×1 | ×1 | The query `source` compiled against `language`, compiled at its first use and shared by every later caller. | `packages/memory-store/ts/repo_map/analysis/grammars.ts:54-66` |
| [`Query`](#interface-Query) | re-export | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/analysis/grammars.ts:17` |

<a id="interface-Language"></a>

**`Language`** · `packages/memory-store/ts/repo_map/analysis/grammars.ts:17` · re-export · ×1 files · ×1 uses

<a id="interface-Node"></a>

**`Node`** · `packages/memory-store/ts/repo_map/analysis/grammars.ts:17` · re-export · ×1 files · ×14 uses

<a id="interface-QueryMatch"></a>

**`QueryMatch`** · `packages/memory-store/ts/repo_map/analysis/grammars.ts:17` · re-export · ×1 files · ×9 uses

<a id="interface-Tree"></a>

**`Tree`** · `packages/memory-store/ts/repo_map/analysis/grammars.ts:17` · re-export · ×1 files · ×1 uses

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

**`parse`** · `packages/memory-store/ts/repo_map/analysis/grammars.ts:43-51` · function · ×1 files · ×1 uses

```ts
export function parse(language: Language, text: string): Tree | null
```

The syntax tree of `text`, or null when the runtime gives none.

<a id="interface-sharedQuery"></a>

**`sharedQuery`** · `packages/memory-store/ts/repo_map/analysis/grammars.ts:54-66` · function · ×1 files · ×1 uses

```ts
export function sharedQuery(language: Language, source: string): Query
```

The query `source` compiled against `language`, compiled at its first use and shared by every later caller.

<a id="interface-Query"></a>

**`Query`** · `packages/memory-store/ts/repo_map/analysis/grammars.ts:17` · re-export · ×0 files · ×0 uses
