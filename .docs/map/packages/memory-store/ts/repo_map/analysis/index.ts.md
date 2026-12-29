# `packages/memory-store/ts/repo_map/analysis/index.ts`

Front door of source analysis: turns file contents into each file's imports, definitions and parse outcome.

The map's pages, staleness checks and import graph need to know what a file offers and which files it depends on. This file runs that analysis for a batch: results come from the parse cache where possible, the rest is parsed, and imports are then mapped to files of the repository.

Consumes:
- File contents, the set of files imports may resolve to, and the contents of the config files the inputs need
- The parse cache under the store directory given in the context

Provides:
- One analysis per input in input order, whichever thread parsed it; a file of unknown language gets an empty one
- Which language support a path has, decided by the path alone

Invariants:
- Only text extraction is cached; import resolution runs on every call, since it depends on which files exist
- Callers must first ask which config files the inputs need and pass their content, else path aliases do not resolve

Facts:
- A call answered wholly from the cache loads no WebAssembly
- It is internal to repo-map and not part of the package's public entry

## Directory

- [`packages/memory-store/ts/repo_map/analysis/`](../analysis.md)

## Imports

- [`packages/memory-store/ts/repo_map/analysis/cache.ts`](cache.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/index.ts`](languages/index.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/pool.ts`](pool.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/resolve.ts`](resolve.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/affected-tests.ts`](../affected-tests.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/test-support.ts`](languages/test-support.ts.md)
- [`packages/memory-store/ts/repo_map/notes/interfaces.ts`](../notes/interfaces.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](../notes/read.ts.md)
- [`packages/memory-store/ts/repo_map/render/pages.ts`](../render/pages.ts.md)
- [`packages/memory-store/ts/repo_map/test-setups.ts`](../test-setups.ts.md)
- [`packages/memory-store/ts/repo_map/usage.ts`](../usage.ts.md)
- [`packages/memory-store/ts/repo_map/views/views.ts`](../views/views.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FileAnalysis`](types.ts.md#interface-FileAnalysis) | re-export | ×6 | ×25 | from packages/memory-store/ts/repo_map/analysis/types.ts | `packages/memory-store/ts/repo_map/analysis/index.ts:12` |
| [`languageOf`](#interface-languageOf) | function | ×6 | ×7 |  | `packages/memory-store/ts/repo_map/analysis/index.ts:14-18` |
| [`ImportRecord`](types.ts.md#interface-ImportRecord) | re-export | ×2 | ×3 | from packages/memory-store/ts/repo_map/analysis/types.ts | `packages/memory-store/ts/repo_map/analysis/index.ts:12` |
| [`LanguageId`](types.ts.md#interface-LanguageId) | re-export | ×2 | ×2 | from packages/memory-store/ts/repo_map/analysis/types.ts | `packages/memory-store/ts/repo_map/analysis/index.ts:12` |
| [`analyseFiles`](#interface-analyseFiles) | function | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/analysis/index.ts:22-36` |
| [`Definition`](types.ts.md#interface-Definition) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/analysis/types.ts | `packages/memory-store/ts/repo_map/analysis/index.ts:12` |
| [`NameUse`](types.ts.md#interface-NameUse) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/analysis/types.ts | `packages/memory-store/ts/repo_map/analysis/index.ts:12` |
| [`ParseOutcome`](types.ts.md#interface-ParseOutcome) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/analysis/types.ts | `packages/memory-store/ts/repo_map/analysis/index.ts:12` |
| [`ReExport`](types.ts.md#interface-ReExport) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/analysis/types.ts | `packages/memory-store/ts/repo_map/analysis/index.ts:12` |
| [`configPathsFor`](resolve.ts.md#interface-configPathsFor) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/analysis/resolve.ts | `packages/memory-store/ts/repo_map/analysis/index.ts:20` |

<a id="interface-FileAnalysis"></a>

**`FileAnalysis`** · `packages/memory-store/ts/repo_map/analysis/index.ts:12` · re-export · ×6 files · ×25 uses

Defined in [`packages/memory-store/ts/repo_map/analysis/types.ts`](types.ts.md#interface-FileAnalysis)

<a id="interface-languageOf"></a>

**`languageOf`** · `packages/memory-store/ts/repo_map/analysis/index.ts:14-18` · function · ×6 files · ×7 uses

```ts
export function languageOf(path: string): LanguageSupport
```

<a id="interface-ImportRecord"></a>

**`ImportRecord`** · `packages/memory-store/ts/repo_map/analysis/index.ts:12` · re-export · ×2 files · ×3 uses

Defined in [`packages/memory-store/ts/repo_map/analysis/types.ts`](types.ts.md#interface-ImportRecord)

<a id="interface-LanguageId"></a>

**`LanguageId`** · `packages/memory-store/ts/repo_map/analysis/index.ts:12` · re-export · ×2 files · ×2 uses

Defined in [`packages/memory-store/ts/repo_map/analysis/types.ts`](types.ts.md#interface-LanguageId)

<a id="interface-analyseFiles"></a>

**`analyseFiles`** · `packages/memory-store/ts/repo_map/analysis/index.ts:22-36` · function · ×2 files · ×2 uses

```ts
export async function analyseFiles(inputs: readonly AnalysisInput[], context: AnalysisContext): Promise<Map<string, FileAnalysis>>
```

<a id="interface-Definition"></a>

**`Definition`** · `packages/memory-store/ts/repo_map/analysis/index.ts:12` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/analysis/types.ts`](types.ts.md#interface-Definition)

<a id="interface-NameUse"></a>

**`NameUse`** · `packages/memory-store/ts/repo_map/analysis/index.ts:12` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/analysis/types.ts`](types.ts.md#interface-NameUse)

<a id="interface-ParseOutcome"></a>

**`ParseOutcome`** · `packages/memory-store/ts/repo_map/analysis/index.ts:12` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/analysis/types.ts`](types.ts.md#interface-ParseOutcome)

<a id="interface-ReExport"></a>

**`ReExport`** · `packages/memory-store/ts/repo_map/analysis/index.ts:12` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/analysis/types.ts`](types.ts.md#interface-ReExport)

<a id="interface-configPathsFor"></a>

**`configPathsFor`** · `packages/memory-store/ts/repo_map/analysis/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/analysis/resolve.ts`](resolve.ts.md#interface-configPathsFor)
