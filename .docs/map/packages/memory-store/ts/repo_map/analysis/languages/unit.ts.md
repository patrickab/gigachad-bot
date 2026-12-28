# `packages/memory-store/ts/repo_map/analysis/languages/unit.ts`

The contract a programming language must fulfil so that source analysis can read its files.

Each supported language is a unit: tree-sitter queries plus a few small pure functions. The doc comments on the query shape are the reference for the capture and property names those queries may use, which the generic extraction interprets. Read them first when adding a language or changing a query.

Provides:
- The shape of a language unit and the meaning of its query captures and properties
- The optional stand-in text by which a unit makes valid forms readable that its grammar reports as errors
- The list of directories above a path, a helper other parts of repo-map share

Invariants:
- A unit parses no source code (the TypeScript unit does parse the config text it is given), reads no file and does not touch the parser library
- What a unit extracts must be decided by code under the analysis folder: the parse cache keys extractions by a hash of those sources, and units declare no version

Facts:
- A query pattern with a `#set!` property must be wrapped whole in parentheses together with its predicates
- Leaving out import resolution makes a language definitions-only: no dependency edges and no cross-file counts

## Directory

- [`packages/memory-store/ts/repo_map/analysis/languages/`](../languages.md)

## Imports

- [`packages/memory-store/ts/repo_map/analysis/types.ts`](../types.ts.md)
- [`packages/memory-store/ts/repo_map/notes/types.ts`](../../notes/types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/affected-tests.ts`](../../affected-tests.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/cache.ts`](../cache.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/extract.ts`](../extract.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/index.ts`](index.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/python.ts`](python.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/rust.ts`](rust.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/typescript.ts`](typescript.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/pool.ts`](../pool.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/resolve.ts`](../resolve.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/tree.ts`](../../module-map/tree.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LanguageUnit`](#interface-LanguageUnit) | interface | ×8 | ×17 |  | `packages/memory-store/ts/repo_map/analysis/languages/unit.ts:11-31` |
| [`ImportResolution`](#interface-ImportResolution) | interface | ×3 | ×3 |  | `packages/memory-store/ts/repo_map/analysis/languages/unit.ts:75-82` |
| [`directoriesAbove`](#interface-directoriesAbove) | function | ×3 | ×4 | `a/b/c.py` -> `.`, `a`, `a/b`. | `packages/memory-store/ts/repo_map/analysis/languages/unit.ts:6-9` |
| [`UnitQueries`](#interface-UnitQueries) | interface | ×1 | ×1 | The tree-sitter queries of a unit. | `packages/memory-store/ts/repo_map/analysis/languages/unit.ts:39-73` |

<a id="interface-LanguageUnit"></a>

**`LanguageUnit`** · `packages/memory-store/ts/repo_map/analysis/languages/unit.ts:11-31` · interface · ×8 files · ×17 uses

```ts
export interface LanguageUnit
```

<a id="interface-ImportResolution"></a>

**`ImportResolution`** · `packages/memory-store/ts/repo_map/analysis/languages/unit.ts:75-82` · interface · ×3 files · ×3 uses

```ts
export interface ImportResolution
```

<a id="interface-directoriesAbove"></a>

**`directoriesAbove`** · `packages/memory-store/ts/repo_map/analysis/languages/unit.ts:6-9` · function · ×3 files · ×4 uses

```ts
export function directoriesAbove(path: string): string[]
```

`a/b/c.py` -> `.`, `a`, `a/b`.

<a id="interface-UnitQueries"></a>

**`UnitQueries`** · `packages/memory-store/ts/repo_map/analysis/languages/unit.ts:39-73` · interface · ×1 files · ×1 uses

```ts
export interface UnitQueries
```

The tree-sitter queries of a unit.

- Set properties with `(#set! <key> "<value>")`, the pattern and its predicates wrapped in parentheses
- Captures starting with `_` are free for predicates
