# `packages/memory-store/ts/repo_map/analysis/languages`

?

## Parent

- [`packages/memory-store/ts/repo_map/analysis/`](../analysis.md)

## Contents

| Name                                          | Description |
| --------------------------------------------- | --- |
| [`fixtures/`](languages/fixtures.md)          | ? |
| [`comments.ts`](languages/comments.ts.md)     | The documentation of units whose doc comment is a `/** … *\/` block or a run of line comments directly above a… |
| [`index.ts`](languages/index.ts.md)           | The registry of language units: every unit of contract repo-map-language-units, found by file extension. |
| [`python.ts`](languages/python.ts.md)         | The unit python (.py). |
| [`rust.ts`](languages/rust.ts.md)             | The unit rust (.rs). |
| [`typescript.ts`](languages/typescript.ts.md) | The units typescript (.ts .mts .cts), tsx (.tsx), javascript (.js .mjs .cjs) and jsx (.jsx): one set of queries,… |
| [`unit.ts`](languages/unit.ts.md)             | The shape of a language unit: what the generic layer (ts/analysis/extract.ts, ts/analysis/resolve.ts) needs to read one… |

## Imports from

- [`packages/memory-store/ts/repo_map/analysis/`](../analysis.md)
- [`packages/memory-store/ts/repo_map/notes/`](../notes.md)

## Imported by

- [`packages/memory-store/ts/repo_map/`](../../repo_map.md)
- [`packages/memory-store/ts/repo_map/analysis/`](../analysis.md)
- [`packages/memory-store/ts/repo_map/analysis/fixtures/`](fixtures.md)
- [`packages/memory-store/ts/repo_map/module-map/`](../module-map.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LanguageUnit`](languages/unit.ts.md#interface-LanguageUnit) | interface | ×4 | ×11 |  | `packages/memory-store/ts/repo_map/analysis/languages/unit.ts:82-103` |
| [`unitFor`](languages/index.ts.md#interface-unitFor) | function | ×4 | ×6 | The unit reading `path`, by its last extension; null for a language repo-map does not know. | `packages/memory-store/ts/repo_map/analysis/languages/index.ts:25-27` |
| [`directoriesAbove`](languages/unit.ts.md#interface-directoriesAbove) | function | ×3 | ×3 | `a/b/c.py` -> `.`, `a`, `a/b`. | `packages/memory-store/ts/repo_map/analysis/languages/unit.ts:77-80` |

**`LanguageUnit`** · `packages/memory-store/ts/repo_map/analysis/languages/unit.ts:82-103` · interface · ×4 files · ×11 uses

```ts
export interface LanguageUnit
```

**`unitFor`** · `packages/memory-store/ts/repo_map/analysis/languages/index.ts:25-27` · function · ×4 files · ×6 uses

```ts
export function unitFor(path: string): LanguageUnit | null
```

The unit reading `path`, by its last extension; null for a language repo-map does not know.

**`directoriesAbove`** · `packages/memory-store/ts/repo_map/analysis/languages/unit.ts:77-80` · function · ×3 files · ×3 uses

```ts
export function directoriesAbove(path: string): string[]
```

`a/b/c.py` -> `.`, `a`, `a/b`.
