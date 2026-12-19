# `ts/analysis/languages`

Per-language units (queries, export rules, doc comments, import resolution) for Python, Rust, TypeScript/JavaScript.

Each unit is data plus small pure functions that the generic analysis layer runs; units parse nothing themselves, so adding a language needs no change outside its unit and the registry. The shared unit shape and query capture conventions are defined once, and the registry finds a unit by file extension.

## Boundaries

- Must not import web-tree-sitter or parse anything itself
- Imports only from ts/analysis/ and ts/notes/
- Used by ts/analysis/ only

## Parent

- [`ts/analysis/`](../analysis.md)

## Contents

| Name                                          | Description |
| --------------------------------------------- | --- |
| [`comments.ts`](languages/comments.ts.md)     | Builds the documentation reader for languages whose doc comments are `/** */` blocks or runs of line comments. |
| [`index.ts`](languages/index.ts.md)           | Registry of the supported language units, found by file extension. |
| [`python.ts`](languages/python.ts.md)         | Language unit for Python: queries, export rule, docstrings and import resolution. |
| [`rust.ts`](languages/rust.ts.md)             | Language unit for Rust: item definitions, `use`/`mod` imports, doc comments and crate-local module resolution. |
| [`typescript.ts`](languages/typescript.ts.md) | Language units for TypeScript, TSX, JavaScript and JSX sharing one set of queries per grammar dialect. |
| [`unit.ts`](languages/unit.ts.md)             | Defines the shape of a language unit and the query capture conventions every unit follows. |

## Imports from

- [`ts/analysis/`](../analysis.md)
- [`ts/notes/`](../notes.md)

## Imported by

- [`ts/analysis/`](../analysis.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LanguageUnit`](languages/unit.ts.md#interface-LanguageUnit) | interface | ×4 | ×11 |  | `ts/analysis/languages/unit.ts:75-96` |
| [`unitFor`](languages/index.ts.md#interface-unitFor) | function | ×3 | ×5 | The unit reading `path`, by its last extension; null for a language repo-map does not know. | `ts/analysis/languages/index.ts:25-27` |

**`LanguageUnit`** · `ts/analysis/languages/unit.ts:75-96` · interface · ×4 files · ×11 uses

```ts
export interface LanguageUnit
```

**`unitFor`** · `ts/analysis/languages/index.ts:25-27` · function · ×3 files · ×5 uses

```ts
export function unitFor(path: string): LanguageUnit | null
```

The unit reading `path`, by its last extension; null for a language repo-map does not know.
