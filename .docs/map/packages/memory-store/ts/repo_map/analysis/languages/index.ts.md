# `packages/memory-store/ts/repo_map/analysis/languages/index.ts`

Lists the programming languages repo-map can analyse and picks the right one for a file by its extension.

A file whose extension no language claims still appears in the map, but without imports and definitions.

Provides:
- The one lookup from path to language reading rules, used on the calling thread and in parse workers alike

Invariants:
- An extension belongs to one language only: a second claim would silently replace the first
- A new language takes effect only once it is listed here

Facts:
- Only the last extension counts, so `x.d.ts` is read as `.ts`

## Directory

- [`packages/memory-store/ts/repo_map/analysis/languages/`](../languages.md)

## Imports

- [`packages/memory-store/ts/repo_map/analysis/languages/python.ts`](python.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/rust.ts`](rust.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/typescript.ts`](typescript.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/unit.ts`](unit.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/analysis/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/resolve.ts`](../resolve.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/worker.ts`](../worker.ts.md)
- [`packages/memory-store/ts/repo_map/test-setups.ts`](../../test-setups.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`unitFor`](#interface-unitFor) | function | ×4 | ×7 | By the last extension of `path`; null for an unknown language. | `packages/memory-store/ts/repo_map/analysis/languages/index.ts:20-22` |
| [`LANGUAGE_UNITS`](#interface-LANGUAGE_UNITS) | constant | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/analysis/languages/index.ts:8-15` |

<a id="interface-unitFor"></a>

**`unitFor`** · `packages/memory-store/ts/repo_map/analysis/languages/index.ts:20-22` · function · ×4 files · ×7 uses

```ts
export function unitFor(path: string): LanguageUnit | null
```

By the last extension of `path`; null for an unknown language.

<a id="interface-LANGUAGE_UNITS"></a>

**`LANGUAGE_UNITS`** · `packages/memory-store/ts/repo_map/analysis/languages/index.ts:8-15` · constant · ×0 files · ×0 uses

```ts
export const LANGUAGE_UNITS: readonly LanguageUnit[]
```
