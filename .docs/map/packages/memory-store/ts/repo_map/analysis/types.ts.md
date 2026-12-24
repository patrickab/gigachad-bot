# `packages/memory-store/ts/repo_map/analysis/types.ts`

Defines the data shapes in which source analysis reports a file's imports, definitions and uses.

The contract between source analysis and the parts of repo-map that read its results.

Consumes:
- The kinds of interface that file notes know

Provides:
- Plain data shapes: no parser object ever reaches a consumer

Invariants:
- All paths are repository-relative with forward slashes, all lines 1-based

Facts:
- A definition with `exported` false can still be imported by other files; the flag states the language's privacy rule
- An outcome of `errors` still carries usable imports and definitions; only `failed` and `no-grammar` carry none
- The optional fields for imports that open a whole module's names are filled by neither the generic extraction nor the resolution step

## Directory

- [`packages/memory-store/ts/repo_map/analysis/`](../analysis.md)

## Imports

- [`packages/memory-store/ts/repo_map/notes/types.ts`](../notes/types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/analysis/extract.ts`](extract.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/index.ts`](index.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/unit.ts`](languages/unit.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/resolve.ts`](resolve.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileAnalysis`](#interface-FileAnalysis) | interface | ×4 | ×13 |  | `packages/memory-store/ts/repo_map/analysis/types.ts:88-101` |
| [`AnalysisContext`](#interface-AnalysisContext) | interface | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/analysis/types.ts:108-115` |
| [`Definition`](#interface-Definition) | interface | ×2 | ×7 | A top-level definition another file can name (members of a type are none). | `packages/memory-store/ts/repo_map/analysis/types.ts:58-71` |
| [`LanguageId`](#interface-LanguageId) | type | ×2 | ×2 | Id of a language unit, e.g. "typescript", "tsx", "javascript", "jsx", "python", "rust". | `packages/memory-store/ts/repo_map/analysis/types.ts:10` |
| [`LanguageSupport`](#interface-LanguageSupport) | type | ×2 | ×2 | What repo-map can do with a file, decided by its path alone. | `packages/memory-store/ts/repo_map/analysis/types.ts:13-22` |
| [`NameUse`](#interface-NameUse) | interface | ×2 | ×2 | How often the file references the local binding of a name an import statement takes. | `packages/memory-store/ts/repo_map/analysis/types.ts:82-86` |
| [`ParseOutcome`](#interface-ParseOutcome) | type | ×2 | ×2 | How the file's text parsed. "errors": a tree with error or missing nodes, still used; "failed": no tree. | `packages/memory-store/ts/repo_map/analysis/types.ts:25` |
| [`AnalysisInput`](#interface-AnalysisInput) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/analysis/types.ts:103-106` |
| [`ImportRecord`](#interface-ImportRecord) | interface | ×1 | ×2 | One import statement's reach into one module. | `packages/memory-store/ts/repo_map/analysis/types.ts:35-55` |
| [`ReExport`](#interface-ReExport) | interface | ×1 | ×1 | A name a file hands on from a resolved file; `name` null = the whole module, `exportedName` null = a star. | `packages/memory-store/ts/repo_map/analysis/types.ts:74-79` |
| [`ImportedName`](#interface-ImportedName) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/analysis/types.ts:27-32` |

<a id="interface-FileAnalysis"></a>

**`FileAnalysis`** · `packages/memory-store/ts/repo_map/analysis/types.ts:88-101` · interface · ×4 files · ×13 uses

```ts
export interface FileAnalysis
```

<a id="interface-AnalysisContext"></a>

**`AnalysisContext`** · `packages/memory-store/ts/repo_map/analysis/types.ts:108-115` · interface · ×2 files · ×2 uses

```ts
export interface AnalysisContext
```

<a id="interface-Definition"></a>

**`Definition`** · `packages/memory-store/ts/repo_map/analysis/types.ts:58-71` · interface · ×2 files · ×7 uses

```ts
export interface Definition
```

A top-level definition another file can name (members of a type are none).

<a id="interface-LanguageId"></a>

**`LanguageId`** · `packages/memory-store/ts/repo_map/analysis/types.ts:10` · type · ×2 files · ×2 uses

```ts
export type LanguageId
```

Id of a language unit, e.g. "typescript", "tsx", "javascript", "jsx", "python", "rust".

<a id="interface-LanguageSupport"></a>

**`LanguageSupport`** · `packages/memory-store/ts/repo_map/analysis/types.ts:13-22` · type · ×2 files · ×2 uses

```ts
export type LanguageSupport
```

What repo-map can do with a file, decided by its path alone.

<a id="interface-NameUse"></a>

**`NameUse`** · `packages/memory-store/ts/repo_map/analysis/types.ts:82-86` · interface · ×2 files · ×2 uses

```ts
export interface NameUse
```

How often the file references the local binding of a name an import statement takes.

<a id="interface-ParseOutcome"></a>

**`ParseOutcome`** · `packages/memory-store/ts/repo_map/analysis/types.ts:25` · type · ×2 files · ×2 uses

```ts
export type ParseOutcome
```

How the file's text parsed. "errors": a tree with error or missing nodes, still used; "failed": no tree.

<a id="interface-AnalysisInput"></a>

**`AnalysisInput`** · `packages/memory-store/ts/repo_map/analysis/types.ts:103-106` · interface · ×1 files · ×1 uses

```ts
export interface AnalysisInput
```

<a id="interface-ImportRecord"></a>

**`ImportRecord`** · `packages/memory-store/ts/repo_map/analysis/types.ts:35-55` · interface · ×1 files · ×2 uses

```ts
export interface ImportRecord
```

One import statement's reach into one module.

<a id="interface-ReExport"></a>

**`ReExport`** · `packages/memory-store/ts/repo_map/analysis/types.ts:74-79` · interface · ×1 files · ×1 uses

```ts
export interface ReExport
```

A name a file hands on from a resolved file; `name` null = the whole module, `exportedName` null = a star.

<a id="interface-ImportedName"></a>

**`ImportedName`** · `packages/memory-store/ts/repo_map/analysis/types.ts:27-32` · interface · ×0 files · ×0 uses

```ts
export interface ImportedName
```
