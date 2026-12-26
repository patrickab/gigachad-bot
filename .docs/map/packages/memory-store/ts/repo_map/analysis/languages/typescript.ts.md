# `packages/memory-store/ts/repo_map/analysis/languages/typescript.ts`

Teaches source analysis to read TypeScript and JavaScript, with JSX: exports, imports, doc comments, path aliases.

One set of rules serves four language variants. The queries are generated per grammar dialect because the JavaScript grammar lacks the TypeScript-only syntax nodes.

Consumes:
- The typescript, tsx and javascript tree-sitter grammars' node names
- `compilerOptions.paths` and `baseUrl` of the nearest `tsconfig.json` or `jsconfig.json`; in the same directory `tsconfig.json` wins
- The shared doc comment reader, with `//` as the line comment marker

Provides:
- Candidate files for an aliased or relative import, tried as written, with an added extension, as the TypeScript source of a JavaScript extension, then as an index file
- A relative import ending in `.`, `..` or `/` gives only the index files of that directory, the repository root included; a path outside the repository gives none
- A stand-in text for two valid TypeScript forms the grammar cannot read: `typeof import()` as first type argument and `export type * from`

Invariants:
- VERSION must be bumped with any change to the queries or functions that alters what is extracted, else the parse cache keeps serving old results; a change to import resolution needs no bump, since it is not cached
- A query naming a TypeScript-only node must stay out of the JavaScript dialect
- A stand-in text is exactly as long as the original, else positions shift and parsing throws

Facts:
- In the stand-in `import` becomes an identifier whose node still gives the text `import`; the imports query finds it by that text
- An import type without `typeof` as first type argument (`f<import("x").B>()`) is not covered and leaves the file with outcome `errors`
- The javascript grammar gives `default` in an import or export list as an unnamed token, which the wildcard `(_)` alone does not match
- Only the nearest config's own `paths` count: `extends` is not followed
- A package import such as a workspace package gives no candidate, so edges between workspace packages are missing unless an alias maps them
- Exported destructuring declarations (`export const { a } = ...`) are not listed as definitions
- `import()` and `require()` count only with a string literal
- A config that does not parse only loses its aliases and raises no error

## Directory

- [`packages/memory-store/ts/repo_map/analysis/languages/`](../languages.md)

## Imports

- [`packages/memory-store/ts/repo_map/analysis/languages/comments.ts`](comments.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/unit.ts`](unit.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/analysis/languages/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`javascriptUnit`](#interface-javascriptUnit) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/analysis/languages/typescript.ts:289` |
| [`jsxUnit`](#interface-jsxUnit) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/analysis/languages/typescript.ts:290` |
| [`tsxUnit`](#interface-tsxUnit) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/analysis/languages/typescript.ts:288` |
| [`typescriptUnit`](#interface-typescriptUnit) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/analysis/languages/typescript.ts:287` |

<a id="interface-javascriptUnit"></a>

**`javascriptUnit`** · `packages/memory-store/ts/repo_map/analysis/languages/typescript.ts:289` · constant · ×1 files · ×1 uses

```ts
export const javascriptUnit
```

<a id="interface-jsxUnit"></a>

**`jsxUnit`** · `packages/memory-store/ts/repo_map/analysis/languages/typescript.ts:290` · constant · ×1 files · ×1 uses

```ts
export const jsxUnit
```

<a id="interface-tsxUnit"></a>

**`tsxUnit`** · `packages/memory-store/ts/repo_map/analysis/languages/typescript.ts:288` · constant · ×1 files · ×1 uses

```ts
export const tsxUnit
```

<a id="interface-typescriptUnit"></a>

**`typescriptUnit`** · `packages/memory-store/ts/repo_map/analysis/languages/typescript.ts:287` · constant · ×1 files · ×1 uses

```ts
export const typescriptUnit
```
