# `packages/memory-store/ts/repo_map/analysis/languages/unit.ts`

The shape of a language unit: what the generic layer (ts/analysis/extract.ts, ts/analysis/resolve.ts) needs to read one…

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
- [`packages/memory-store/ts/repo_map/module-map/render.ts`](../../module-map/render.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/tree.ts`](../../module-map/tree.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LanguageUnit`](#interface-LanguageUnit) | interface | ×8 | ×16 |  | `packages/memory-store/ts/repo_map/analysis/languages/unit.ts:82-103` |
| [`directoriesAbove`](#interface-directoriesAbove) | function | ×4 | ×4 | `a/b/c.py` -> `.`, `a`, `a/b`. | `packages/memory-store/ts/repo_map/analysis/languages/unit.ts:77-80` |
| [`ImportResolution`](#interface-ImportResolution) | interface | ×3 | ×3 |  | `packages/memory-store/ts/repo_map/analysis/languages/unit.ts:114-127` |
| [`UnitQueries`](#interface-UnitQueries) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/analysis/languages/unit.ts:105-112` |

<a id="interface-LanguageUnit"></a>

**`LanguageUnit`** · `packages/memory-store/ts/repo_map/analysis/languages/unit.ts:82-103` · interface · ×8 files · ×16 uses

```ts
export interface LanguageUnit
```

<a id="interface-directoriesAbove"></a>

**`directoriesAbove`** · `packages/memory-store/ts/repo_map/analysis/languages/unit.ts:77-80` · function · ×4 files · ×4 uses

```ts
export function directoriesAbove(path: string): string[]
```

`a/b/c.py` -> `.`, `a`, `a/b`.

<a id="interface-ImportResolution"></a>

**`ImportResolution`** · `packages/memory-store/ts/repo_map/analysis/languages/unit.ts:114-127` · interface · ×3 files · ×3 uses

```ts
export interface ImportResolution
```

<a id="interface-UnitQueries"></a>

**`UnitQueries`** · `packages/memory-store/ts/repo_map/analysis/languages/unit.ts:105-112` · interface · ×1 files · ×1 uses

```ts
export interface UnitQueries
```
