# `packages/memory-store/ts/repo_map/analysis/languages/index.ts`

The registry of language units: every unit of contract repo-map-language-units, found by file extension.

## Directory

- [`packages/memory-store/ts/repo_map/analysis/languages/`](../languages.md)

## Imports

- [`packages/memory-store/ts/repo_map/analysis/languages/python.ts`](python.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/rust.ts`](rust.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/typescript.ts`](typescript.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/unit.ts`](unit.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/analysis/fixtures/faulty-worker.ts`](../fixtures/faulty-worker.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/resolve.ts`](../resolve.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/worker.ts`](../worker.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`unitFor`](#interface-unitFor) | function | ×4 | ×6 | The unit reading `path`, by its last extension; null for a language repo-map does not know. | `packages/memory-store/ts/repo_map/analysis/languages/index.ts:25-27` |
| [`LANGUAGE_UNITS`](#interface-LANGUAGE_UNITS) | constant | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/analysis/languages/index.ts:13-20` |

<a id="interface-unitFor"></a>

**`unitFor`** · `packages/memory-store/ts/repo_map/analysis/languages/index.ts:25-27` · function · ×4 files · ×6 uses

```ts
export function unitFor(path: string): LanguageUnit | null
```

The unit reading `path`, by its last extension; null for a language repo-map does not know.

<a id="interface-LANGUAGE_UNITS"></a>

**`LANGUAGE_UNITS`** · `packages/memory-store/ts/repo_map/analysis/languages/index.ts:13-20` · constant · ×0 files · ×0 uses

```ts
export const LANGUAGE_UNITS: readonly LanguageUnit[]
```
