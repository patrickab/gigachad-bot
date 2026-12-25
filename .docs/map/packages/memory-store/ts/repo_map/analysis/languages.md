# `packages/memory-store/ts/repo_map/analysis/languages`

Per-language rules by which repo-map finds definitions, imports and doc comments in Python, Rust and TypeScript.

Repo-map's source analysis is generic: what differs between languages is kept here as one unit per language, made of tree-sitter queries (patterns over the parsed syntax tree) and a few small pure functions. `typescript.ts` builds four units from one set of rules: TypeScript, TSX, JavaScript and JSX. A file in a language without a unit still appears in the map, but without imports and definitions.

The analysis asks `index.ts` for the unit of a path by its last extension, runs that unit's queries itself and interprets the captures as `unit.ts` defines them. For an import the unit returns candidate files, from which dependency edges come; a package imported by its name gives none in Rust, and in TypeScript only through a path alias. What the queries and functions extract from a file is cached under the unit's version, so changing them without a version bump keeps serving old results for unchanged files; import resolution is not cached and runs on every call.

## Boundaries

- A language unit parses no source code, reads no file and does not touch the parser library: the generic analysis does that; the TypeScript unit does parse the config text it is given
- A language's new needs extend the shared contract only by an additive optional field

## Where to change

- Support another programming language: `packages/memory-store/ts/repo_map/analysis/languages/index.ts`, `packages/memory-store/ts/repo_map/analysis/languages/unit.ts`
- Change how doc comments are cleaned up (TypeScript holds its own copy of the rules): `packages/memory-store/ts/repo_map/analysis/languages/comments.ts`, `packages/memory-store/ts/repo_map/analysis/languages/typescript.ts`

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
| [`LanguageUnit`](languages/unit.ts.md#interface-LanguageUnit) | interface | ×4 | ×12 |  | `packages/memory-store/ts/repo_map/analysis/languages/unit.ts:83-109` |
| [`directoriesAbove`](languages/unit.ts.md#interface-directoriesAbove) | function | ×3 | ×3 | `a/b/c.py` -> `.`, `a`, `a/b`. | `packages/memory-store/ts/repo_map/analysis/languages/unit.ts:78-81` |
| [`unitFor`](languages/index.ts.md#interface-unitFor) | function | ×3 | ×5 | The unit reading `path`, by its last extension; null for a language repo-map does not know. | `packages/memory-store/ts/repo_map/analysis/languages/index.ts:25-27` |

**`LanguageUnit`** · `packages/memory-store/ts/repo_map/analysis/languages/unit.ts:83-109` · interface · ×4 files · ×12 uses

```ts
export interface LanguageUnit
```

**`directoriesAbove`** · `packages/memory-store/ts/repo_map/analysis/languages/unit.ts:78-81` · function · ×3 files · ×3 uses

```ts
export function directoriesAbove(path: string): string[]
```

`a/b/c.py` -> `.`, `a`, `a/b`.

**`unitFor`** · `packages/memory-store/ts/repo_map/analysis/languages/index.ts:25-27` · function · ×3 files · ×5 uses

```ts
export function unitFor(path: string): LanguageUnit | null
```

The unit reading `path`, by its last extension; null for a language repo-map does not know.
