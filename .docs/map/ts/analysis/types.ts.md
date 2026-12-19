# `ts/analysis/types.ts`

Plain-data shapes of source analysis: language support, definitions, import records, re-exports and name uses.

No tree-sitter object ever reaches a consumer of these shapes.

Consumes:
- InterfaceKind from ts/notes/types.ts

Provides:
- FileAnalysis, Definition, ImportRecord, ImportedName, ReExport, NameUse
- LanguageSupport, ParseOutcome, AnalysisInput, AnalysisContext

Invariants:
- ParseOutcome `errors` still yields a usable tree; `failed` yields none
- ImportRecord.resolved never contains the importing file

## Directory

- [`ts/analysis/`](../analysis.md)

## Imports

- [`ts/notes/types.ts`](../notes/types.ts.md)

## Imported by

- [`ts/analysis/extract.ts`](extract.ts.md)
- [`ts/analysis/index.ts`](index.ts.md)
- [`ts/analysis/languages/unit.ts`](languages/unit.ts.md)
- [`ts/analysis/resolve.ts`](resolve.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileAnalysis`](#interface-FileAnalysis) | interface | ×4 | ×13 |  | `ts/analysis/types.ts:88-101` |
| [`AnalysisContext`](#interface-AnalysisContext) | interface | ×2 | ×2 |  | `ts/analysis/types.ts:108-115` |
| [`Definition`](#interface-Definition) | interface | ×2 | ×7 | A top-level definition another file can name (members of a type are none). | `ts/analysis/types.ts:58-71` |
| [`LanguageId`](#interface-LanguageId) | type | ×2 | ×2 | Id of a language unit, e.g. "typescript", "tsx", "javascript", "jsx", "python", "rust". | `ts/analysis/types.ts:10` |
| [`LanguageSupport`](#interface-LanguageSupport) | type | ×2 | ×2 | What repo-map can do with a file, decided by its path alone. | `ts/analysis/types.ts:13-22` |
| [`NameUse`](#interface-NameUse) | interface | ×2 | ×2 | How often the file references the local binding of a name an import statement takes. | `ts/analysis/types.ts:82-86` |
| [`ParseOutcome`](#interface-ParseOutcome) | type | ×2 | ×2 | How the file's text parsed. "errors": a tree with error or missing nodes, still used; "failed": no tree. | `ts/analysis/types.ts:25` |
| [`AnalysisInput`](#interface-AnalysisInput) | interface | ×1 | ×1 |  | `ts/analysis/types.ts:103-106` |
| [`ImportRecord`](#interface-ImportRecord) | interface | ×1 | ×2 | One import statement's reach into one module. | `ts/analysis/types.ts:35-55` |
| [`ReExport`](#interface-ReExport) | interface | ×1 | ×1 | A name a file hands on from a resolved file; `name` null = the whole module, `exportedName` null = a star. | `ts/analysis/types.ts:74-79` |
| [`ImportedName`](#interface-ImportedName) | interface | ×0 | ×0 |  | `ts/analysis/types.ts:27-32` |

<a id="interface-FileAnalysis"></a>

**`FileAnalysis`** · `ts/analysis/types.ts:88-101` · interface · ×4 files · ×13 uses

```ts
export interface FileAnalysis
```

<a id="interface-AnalysisContext"></a>

**`AnalysisContext`** · `ts/analysis/types.ts:108-115` · interface · ×2 files · ×2 uses

```ts
export interface AnalysisContext
```

<a id="interface-Definition"></a>

**`Definition`** · `ts/analysis/types.ts:58-71` · interface · ×2 files · ×7 uses

```ts
export interface Definition
```

A top-level definition another file can name (members of a type are none).

<a id="interface-LanguageId"></a>

**`LanguageId`** · `ts/analysis/types.ts:10` · type · ×2 files · ×2 uses

```ts
export type LanguageId
```

Id of a language unit, e.g. "typescript", "tsx", "javascript", "jsx", "python", "rust".

<a id="interface-LanguageSupport"></a>

**`LanguageSupport`** · `ts/analysis/types.ts:13-22` · type · ×2 files · ×2 uses

```ts
export type LanguageSupport
```

What repo-map can do with a file, decided by its path alone.

<a id="interface-NameUse"></a>

**`NameUse`** · `ts/analysis/types.ts:82-86` · interface · ×2 files · ×2 uses

```ts
export interface NameUse
```

How often the file references the local binding of a name an import statement takes.

<a id="interface-ParseOutcome"></a>

**`ParseOutcome`** · `ts/analysis/types.ts:25` · type · ×2 files · ×2 uses

```ts
export type ParseOutcome
```

How the file's text parsed. "errors": a tree with error or missing nodes, still used; "failed": no tree.

<a id="interface-AnalysisInput"></a>

**`AnalysisInput`** · `ts/analysis/types.ts:103-106` · interface · ×1 files · ×1 uses

```ts
export interface AnalysisInput
```

<a id="interface-ImportRecord"></a>

**`ImportRecord`** · `ts/analysis/types.ts:35-55` · interface · ×1 files · ×2 uses

```ts
export interface ImportRecord
```

One import statement's reach into one module.

<a id="interface-ReExport"></a>

**`ReExport`** · `ts/analysis/types.ts:74-79` · interface · ×1 files · ×1 uses

```ts
export interface ReExport
```

A name a file hands on from a resolved file; `name` null = the whole module, `exportedName` null = a star.

<a id="interface-ImportedName"></a>

**`ImportedName`** · `ts/analysis/types.ts:27-32` · interface · ×0 files · ×0 uses

```ts
export interface ImportedName
```
