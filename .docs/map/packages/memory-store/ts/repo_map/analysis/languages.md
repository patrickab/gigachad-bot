# `packages/memory-store/ts/repo_map/analysis/languages`

Per-language rules by which repo-map finds definitions, imports and doc comments in Python, Rust and TypeScript.

Repo-map's source analysis is generic: what differs between languages is kept here as one unit per language, made of tree-sitter queries (patterns over the parsed syntax tree) and a few small pure functions. `typescript.ts` builds four units from one set of rules: TypeScript, TSX, JavaScript and JSX. A file in a language without a unit still appears in the map, but without imports and definitions.

The analysis asks `index.ts` for the unit of a path by its last extension, runs that unit's queries itself and interprets the captures as `unit.ts` defines them. For an import the unit returns candidate files, from which dependency edges come; a package imported by its name gives none in Rust, and in TypeScript only through a path alias. What the queries and functions extract from a file is cached under a key that includes the analysis source code, so a change here never reuses old results; import resolution is not cached and runs on every call.

## Boundaries

- A language unit parses no source code, reads no file and does not touch the parser library: the generic analysis does that; the TypeScript unit does parse the config text it is given

## Where to change

- Support another programming language: `packages/memory-store/ts/repo_map/analysis/languages/index.ts`, `packages/memory-store/ts/repo_map/analysis/languages/unit.ts`
- Change how doc comments are trimmed and dedented; Python docstrings and the header comments of `module-map/` use the same helpers: `packages/memory-store/ts/repo_map/analysis/languages/comments.ts`

## Parent

- [`packages/memory-store/ts/repo_map/analysis/`](../analysis.md)

## Contents

| Name                                              | Description |
| ------------------------------------------------- | --- |
| [`comments.ts`](languages/comments.ts.md)         | Turns doc comments into plain documentation text, with the line trimming that other comment readers share. |
| [`index.ts`](languages/index.ts.md)               | Lists the programming languages repo-map can analyse and picks the right one for a file by its extension. |
| [`python.ts`](languages/python.ts.md)             | Teaches source analysis to read Python: its definitions, imports, docstrings and module lookup. |
| [`rust.ts`](languages/rust.ts.md)                 | Teaches source analysis to read Rust: its items, `use` and `mod` statements, doc comments and module lookup. |
| [`test-support.ts`](languages/test-support.ts.md) | Test helpers that analyse one source file and read its imports, used names and definitions for the language tests. |
| [`typescript.ts`](languages/typescript.ts.md)     | Teaches source analysis to read TypeScript and JavaScript, with JSX: exports, imports, doc comments, path aliases. |
| [`unit.ts`](languages/unit.ts.md)                 | The contract a programming language must fulfil so that source analysis can read its files. |

## Imports from

- [`packages/memory-store/ts/`](../../../ts.md)
- [`packages/memory-store/ts/repo_map/`](../../repo_map.md)
- [`packages/memory-store/ts/repo_map/analysis/`](../analysis.md)
- [`packages/memory-store/ts/repo_map/notes/`](../notes.md)

## Imported by

- [`packages/memory-store/ts/repo_map/`](../../repo_map.md)
- [`packages/memory-store/ts/repo_map/analysis/`](../analysis.md)
- [`packages/memory-store/ts/repo_map/module-map/`](../module-map.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LanguageUnit`](languages/unit.ts.md#interface-LanguageUnit) | interface | ×4 | ×11 |  | `packages/memory-store/ts/repo_map/analysis/languages/unit.ts:5-23` |
| [`unitFor`](languages/index.ts.md#interface-unitFor) | function | ×4 | ×7 | By the last extension of `path`; null for an unknown language. | `packages/memory-store/ts/repo_map/analysis/languages/index.ts:20-22` |
| [`dedentedLines`](languages/comments.ts.md#interface-dedentedLines) | function | ×1 | ×1 | `lines` without trailing whitespace and without the indentation its non-blank lines share. | `packages/memory-store/ts/repo_map/analysis/languages/comments.ts:33-38` |
| [`textWithoutOuterBlankLines`](languages/comments.ts.md#interface-textWithoutOuterBlankLines) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/analysis/languages/comments.ts:40-42` |

**`LanguageUnit`** · `packages/memory-store/ts/repo_map/analysis/languages/unit.ts:5-23` · interface · ×4 files · ×11 uses

```ts
export interface LanguageUnit
```

**`unitFor`** · `packages/memory-store/ts/repo_map/analysis/languages/index.ts:20-22` · function · ×4 files · ×7 uses

```ts
export function unitFor(path: string): LanguageUnit | null
```

By the last extension of `path`; null for an unknown language.

**`dedentedLines`** · `packages/memory-store/ts/repo_map/analysis/languages/comments.ts:33-38` · function · ×1 files · ×1 uses

```ts
export function dedentedLines(lines: readonly string[]): string[]
```

`lines` without trailing whitespace and without the indentation its non-blank lines share.

**`textWithoutOuterBlankLines`** · `packages/memory-store/ts/repo_map/analysis/languages/comments.ts:40-42` · function · ×1 files · ×1 uses

```ts
export function textWithoutOuterBlankLines(lines: readonly string[]): string
```
