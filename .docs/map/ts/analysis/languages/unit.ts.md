# `ts/analysis/languages/unit.ts`

Defines the shape of a language unit and the query capture conventions every unit follows.

A unit is data plus small pure functions; it parses nothing and imports nothing of web-tree-sitter. The header documents the captures and properties (`@definition.*`, `@import.*`, `@export.*`, `@local.*`, `@comment`) the generic layer reads, so adding a language needs no change outside the unit and registry.

Consumes:
- LanguageId (ts/analysis/types.ts) and InterfaceKind (ts/notes/types.ts)

Provides:
- LanguageUnit, UnitQueries, ImportResolution types

Invariants:
- `version` must be bumped whenever a unit's queries or functions change what an extraction holds
- A `(#set! ...)` property needs its whole pattern wrapped in parentheses with its predicates
- A capture starting with `_` belongs to the unit's own predicates

Facts:
- The shape is declared not final: new needs extend it by additive optional fields

## Directory

- [`ts/analysis/languages/`](../languages.md)

## Imports

- [`ts/analysis/types.ts`](../types.ts.md)
- [`ts/notes/types.ts`](../../notes/types.ts.md)

## Imported by

- [`ts/analysis/cache.ts`](../cache.ts.md)
- [`ts/analysis/extract.ts`](../extract.ts.md)
- [`ts/analysis/languages/index.ts`](index.ts.md)
- [`ts/analysis/languages/python.ts`](python.ts.md)
- [`ts/analysis/languages/rust.ts`](rust.ts.md)
- [`ts/analysis/languages/typescript.ts`](typescript.ts.md)
- [`ts/analysis/pool.ts`](../pool.ts.md)
- [`ts/analysis/resolve.ts`](../resolve.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`LanguageUnit`](#interface-LanguageUnit) | interface | ×8 | ×16 |  | `ts/analysis/languages/unit.ts:75-96` |
| [`ImportResolution`](#interface-ImportResolution) | interface | ×3 | ×3 |  | `ts/analysis/languages/unit.ts:107-120` |
| [`UnitQueries`](#interface-UnitQueries) | interface | ×1 | ×1 |  | `ts/analysis/languages/unit.ts:98-105` |

<a id="interface-LanguageUnit"></a>

**`LanguageUnit`** · `ts/analysis/languages/unit.ts:75-96` · interface · ×8 files · ×16 uses

```ts
export interface LanguageUnit
```

<a id="interface-ImportResolution"></a>

**`ImportResolution`** · `ts/analysis/languages/unit.ts:107-120` · interface · ×3 files · ×3 uses

```ts
export interface ImportResolution
```

<a id="interface-UnitQueries"></a>

**`UnitQueries`** · `ts/analysis/languages/unit.ts:98-105` · interface · ×1 files · ×1 uses

```ts
export interface UnitQueries
```
