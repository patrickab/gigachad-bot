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
| [`FileAnalysis`](#interface-FileAnalysis) | interface | ×5 | ×20 |  | `packages/memory-store/ts/repo_map/analysis/types.ts:75-86` |
| [`LanguageId`](#interface-LanguageId) | type | ×3 | ×3 | e.g. "typescript", "tsx", "python". | `packages/memory-store/ts/repo_map/analysis/types.ts:5` |
| [`AnalysisContext`](#interface-AnalysisContext) | interface | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/analysis/types.ts:93-100` |
| [`Definition`](#interface-Definition) | interface | ×2 | ×7 | A top-level definition another file can name. | `packages/memory-store/ts/repo_map/analysis/types.ts:45-58` |
| [`ImportRecord`](#interface-ImportRecord) | interface | ×2 | ×3 | One import statement's reach into one module. | `packages/memory-store/ts/repo_map/analysis/types.ts:27-42` |
| [`LanguageSupport`](#interface-LanguageSupport) | type | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/analysis/types.ts:7-15` |
| [`NameUse`](#interface-NameUse) | interface | ×2 | ×2 | How often the file references a name it imports. | `packages/memory-store/ts/repo_map/analysis/types.ts:69-73` |
| [`ParseOutcome`](#interface-ParseOutcome) | type | ×2 | ×2 | "errors": the tree has error or missing nodes but is still used; "failed": no tree. | `packages/memory-store/ts/repo_map/analysis/types.ts:18` |
| [`AnalysisInput`](#interface-AnalysisInput) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/analysis/types.ts:88-91` |
| [`ReExport`](#interface-ReExport) | interface | ×1 | ×1 | A name a file re-exports from another; `name` null = the whole module, `exportedName` null = a star. | `packages/memory-store/ts/repo_map/analysis/types.ts:61-66` |
| [`ImportedName`](#interface-ImportedName) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/analysis/types.ts:20-24` |

<a id="interface-FileAnalysis"></a>

**`FileAnalysis`** · `packages/memory-store/ts/repo_map/analysis/types.ts:75-86` · interface · ×5 files · ×20 uses

```ts
export interface FileAnalysis
```

<a id="interface-LanguageId"></a>

**`LanguageId`** · `packages/memory-store/ts/repo_map/analysis/types.ts:5` · type · ×3 files · ×3 uses

```ts
export type LanguageId
```

e.g. "typescript", "tsx", "python".

<a id="interface-AnalysisContext"></a>

**`AnalysisContext`** · `packages/memory-store/ts/repo_map/analysis/types.ts:93-100` · interface · ×2 files · ×2 uses

```ts
export interface AnalysisContext
```

<a id="interface-Definition"></a>

**`Definition`** · `packages/memory-store/ts/repo_map/analysis/types.ts:45-58` · interface · ×2 files · ×7 uses

```ts
export interface Definition
```

A top-level definition another file can name.

<a id="interface-ImportRecord"></a>

**`ImportRecord`** · `packages/memory-store/ts/repo_map/analysis/types.ts:27-42` · interface · ×2 files · ×3 uses

```ts
export interface ImportRecord
```

One import statement's reach into one module.

<a id="interface-LanguageSupport"></a>

**`LanguageSupport`** · `packages/memory-store/ts/repo_map/analysis/types.ts:7-15` · type · ×2 files · ×2 uses

```ts
export type LanguageSupport
```

<a id="interface-NameUse"></a>

**`NameUse`** · `packages/memory-store/ts/repo_map/analysis/types.ts:69-73` · interface · ×2 files · ×2 uses

```ts
export interface NameUse
```

How often the file references a name it imports.

<a id="interface-ParseOutcome"></a>

**`ParseOutcome`** · `packages/memory-store/ts/repo_map/analysis/types.ts:18` · type · ×2 files · ×2 uses

```ts
export type ParseOutcome
```

"errors": the tree has error or missing nodes but is still used; "failed": no tree.

<a id="interface-AnalysisInput"></a>

**`AnalysisInput`** · `packages/memory-store/ts/repo_map/analysis/types.ts:88-91` · interface · ×1 files · ×1 uses

```ts
export interface AnalysisInput
```

<a id="interface-ReExport"></a>

**`ReExport`** · `packages/memory-store/ts/repo_map/analysis/types.ts:61-66` · interface · ×1 files · ×1 uses

```ts
export interface ReExport
```

A name a file re-exports from another; `name` null = the whole module, `exportedName` null = a star.

<a id="interface-ImportedName"></a>

**`ImportedName`** · `packages/memory-store/ts/repo_map/analysis/types.ts:20-24` · interface · ×0 files · ×0 uses

```ts
export interface ImportedName
```
