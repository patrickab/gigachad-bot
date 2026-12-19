# `ts/analysis/languages/typescript.ts`

Language units for TypeScript, TSX, JavaScript and JSX sharing one set of queries per grammar dialect.

Data and small pure functions the generic analysis layer runs; it parses nothing itself.

Consumes:
- LanguageUnit shapes (unit.ts)
- Bun.JSONC.parse for tsconfig.json and jsconfig.json
- tree-sitter typescript, tsx and javascript grammar node names via queries

Provides:
- typescriptUnit, tsxUnit, javascriptUnit, jsxUnit

Invariants:
- Exported: a declaration of an export statement, or a top-level declaration named by a local export list; `export default` gives name `default`
- Relative specifiers resolve against the importing directory; aliases come from compilerOptions.paths of the nearest tsconfig.json, before a jsconfig.json of the same directory; `extends` is not followed; an unparsable config gives no alias
- Candidates in order: path itself, added script extensions, TypeScript counterpart of a .js/.jsx/.mjs/.cjs path, index files; paths outside the repository give none
- The JavaScript grammar lacks TypeScript-only node types, hence two query dialects

Facts:
- Unit version is 3
- dedentedText duplicates logic also present in python.ts and comments.ts

## Directory

- [`ts/analysis/languages/`](../languages.md)

## Imports

- [`ts/analysis/languages/unit.ts`](unit.ts.md)

## Imported by

- [`ts/analysis/languages/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`javascriptUnit`](#interface-javascriptUnit) | constant | ×1 | ×1 |  | `ts/analysis/languages/typescript.ts:275` |
| [`jsxUnit`](#interface-jsxUnit) | constant | ×1 | ×1 |  | `ts/analysis/languages/typescript.ts:276` |
| [`tsxUnit`](#interface-tsxUnit) | constant | ×1 | ×1 |  | `ts/analysis/languages/typescript.ts:274` |
| [`typescriptUnit`](#interface-typescriptUnit) | constant | ×1 | ×1 |  | `ts/analysis/languages/typescript.ts:273` |

<a id="interface-javascriptUnit"></a>

**`javascriptUnit`** · `ts/analysis/languages/typescript.ts:275` · constant · ×1 files · ×1 uses

```ts
export const javascriptUnit
```

<a id="interface-jsxUnit"></a>

**`jsxUnit`** · `ts/analysis/languages/typescript.ts:276` · constant · ×1 files · ×1 uses

```ts
export const jsxUnit
```

<a id="interface-tsxUnit"></a>

**`tsxUnit`** · `ts/analysis/languages/typescript.ts:274` · constant · ×1 files · ×1 uses

```ts
export const tsxUnit
```

<a id="interface-typescriptUnit"></a>

**`typescriptUnit`** · `ts/analysis/languages/typescript.ts:273` · constant · ×1 files · ×1 uses

```ts
export const typescriptUnit
```
