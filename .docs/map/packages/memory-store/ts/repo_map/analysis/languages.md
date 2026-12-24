# `packages/memory-store/ts/repo_map/analysis/languages`

?

## Parent

- [`packages/memory-store/ts/repo_map/analysis/`](../analysis.md)

## Contents

| Name                                          | Description |
| --------------------------------------------- | --- |
| [`comments.ts`](languages/comments.ts.md)     | Turns the doc comments directly above a definition into plain documentation text. |
| [`index.ts`](languages/index.ts.md)           | Lists the programming languages repo-map can analyse and picks the right one for a file by its extension. |
| [`python.ts`](languages/python.ts.md)         | Teaches source analysis to read Python: its definitions, imports, docstrings and module lookup. |
| [`rust.ts`](languages/rust.ts.md)             | Teaches source analysis to read Rust: its items, `use` and `mod` statements, doc comments and module lookup. |
| [`typescript.ts`](languages/typescript.ts.md) | Teaches source analysis to read TypeScript and JavaScript, with JSX: exports, imports, doc comments, path aliases. |
| [`unit.ts`](languages/unit.ts.md)             | The contract a programming language must fulfil so that source analysis can read its files. |

## Imports from

- [`packages/memory-store/ts/repo_map/analysis/`](../analysis.md)
- [`packages/memory-store/ts/repo_map/notes/`](../notes.md)

## Imported by

- [`packages/memory-store/ts/repo_map/`](../../repo_map.md)
- [`packages/memory-store/ts/repo_map/analysis/`](../analysis.md)
- [`packages/memory-store/ts/repo_map/module-map/`](../module-map.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LanguageUnit`](languages/unit.ts.md#interface-LanguageUnit) | interface | ×4 | ×11 |  | `packages/memory-store/ts/repo_map/analysis/languages/unit.ts:82-103` |
| [`directoriesAbove`](languages/unit.ts.md#interface-directoriesAbove) | function | ×3 | ×3 | `a/b/c.py` -> `.`, `a`, `a/b`. | `packages/memory-store/ts/repo_map/analysis/languages/unit.ts:77-80` |
| [`unitFor`](languages/index.ts.md#interface-unitFor) | function | ×3 | ×5 | The unit reading `path`, by its last extension; null for a language repo-map does not know. | `packages/memory-store/ts/repo_map/analysis/languages/index.ts:25-27` |

**`LanguageUnit`** · `packages/memory-store/ts/repo_map/analysis/languages/unit.ts:82-103` · interface · ×4 files · ×11 uses

```ts
export interface LanguageUnit
```

**`directoriesAbove`** · `packages/memory-store/ts/repo_map/analysis/languages/unit.ts:77-80` · function · ×3 files · ×3 uses

```ts
export function directoriesAbove(path: string): string[]
```

`a/b/c.py` -> `.`, `a`, `a/b`.

**`unitFor`** · `packages/memory-store/ts/repo_map/analysis/languages/index.ts:25-27` · function · ×3 files · ×5 uses

```ts
export function unitFor(path: string): LanguageUnit | null
```

The unit reading `path`, by its last extension; null for a language repo-map does not know.
