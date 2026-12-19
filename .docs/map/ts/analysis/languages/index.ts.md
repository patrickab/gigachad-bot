# `ts/analysis/languages/index.ts`

Registry of the supported language units, found by file extension.

Consumes:
- The typescript, tsx, javascript, jsx, python and rust units

Provides:
- LANGUAGE_UNITS
- unitFor(path) -> LanguageUnit | null

Invariants:
- Exactly TypeScript, TSX, JavaScript, JSX, Python and Rust; every extension belongs to one unit only
- Adding a language means a unit file plus a line here

## Directory

- [`ts/analysis/languages/`](../languages.md)

## Imports

- [`ts/analysis/languages/python.ts`](python.ts.md)
- [`ts/analysis/languages/rust.ts`](rust.ts.md)
- [`ts/analysis/languages/typescript.ts`](typescript.ts.md)
- [`ts/analysis/languages/unit.ts`](unit.ts.md)

## Imported by

- [`ts/analysis/index.ts`](../index.ts.md)
- [`ts/analysis/resolve.ts`](../resolve.ts.md)
- [`ts/analysis/worker.ts`](../worker.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`unitFor`](#interface-unitFor) | function | ×3 | ×5 | The unit reading `path`, by its last extension; null for a language repo-map does not know. | `ts/analysis/languages/index.ts:25-27` |
| [`LANGUAGE_UNITS`](#interface-LANGUAGE_UNITS) | constant | ×0 | ×0 |  | `ts/analysis/languages/index.ts:13-20` |

<a id="interface-unitFor"></a>

**`unitFor`** · `ts/analysis/languages/index.ts:25-27` · function · ×3 files · ×5 uses

```ts
export function unitFor(path: string): LanguageUnit | null
```

The unit reading `path`, by its last extension; null for a language repo-map does not know.

<a id="interface-LANGUAGE_UNITS"></a>

**`LANGUAGE_UNITS`** · `ts/analysis/languages/index.ts:13-20` · constant · ×0 files · ×0 uses

```ts
export const LANGUAGE_UNITS: readonly LanguageUnit[]
```
