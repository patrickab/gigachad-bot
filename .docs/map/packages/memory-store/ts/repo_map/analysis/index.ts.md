# `packages/memory-store/ts/repo_map/analysis/index.ts`

The source analysis of repo-map (contract repo-map-source-analysis): language support, imports resolved to files,…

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
- [`packages/memory-store/ts/repo_map/notes/interfaces.ts`](../notes/interfaces.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](../notes/read.ts.md)
- [`packages/memory-store/ts/repo_map/render/pages.ts`](../render/pages.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`languageOf`](#interface-languageOf) | function | ×4 | ×5 |  | `packages/memory-store/ts/repo_map/analysis/index.ts:22-24` |
| [`FileAnalysis`](types.ts.md#interface-FileAnalysis) | re-export | ×2 | ×9 | from packages/memory-store/ts/repo_map/analysis/types.ts | `packages/memory-store/ts/repo_map/analysis/index.ts:20` |
| [`LanguageId`](types.ts.md#interface-LanguageId) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/analysis/types.ts | `packages/memory-store/ts/repo_map/analysis/index.ts:20` |
| [`NameUse`](types.ts.md#interface-NameUse) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/analysis/types.ts | `packages/memory-store/ts/repo_map/analysis/index.ts:20` |
| [`ParseOutcome`](types.ts.md#interface-ParseOutcome) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/analysis/types.ts | `packages/memory-store/ts/repo_map/analysis/index.ts:20` |
| [`analyseFiles`](#interface-analyseFiles) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/analysis/index.ts:28-42` |
| [`configPathsFor`](resolve.ts.md#interface-configPathsFor) | re-export | ×1 | ×1 | from packages/memory-store/ts/repo_map/analysis/resolve.ts | `packages/memory-store/ts/repo_map/analysis/index.ts:26` |

<a id="interface-languageOf"></a>

**`languageOf`** · `packages/memory-store/ts/repo_map/analysis/index.ts:22-24` · function · ×4 files · ×5 uses

```ts
export function languageOf(path: string): LanguageSupport
```

<a id="interface-FileAnalysis"></a>

**`FileAnalysis`** · `packages/memory-store/ts/repo_map/analysis/index.ts:20` · re-export · ×2 files · ×9 uses

Defined in [`packages/memory-store/ts/repo_map/analysis/types.ts`](types.ts.md#interface-FileAnalysis)

<a id="interface-LanguageId"></a>

**`LanguageId`** · `packages/memory-store/ts/repo_map/analysis/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/analysis/types.ts`](types.ts.md#interface-LanguageId)

<a id="interface-NameUse"></a>

**`NameUse`** · `packages/memory-store/ts/repo_map/analysis/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/analysis/types.ts`](types.ts.md#interface-NameUse)

<a id="interface-ParseOutcome"></a>

**`ParseOutcome`** · `packages/memory-store/ts/repo_map/analysis/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/analysis/types.ts`](types.ts.md#interface-ParseOutcome)

<a id="interface-analyseFiles"></a>

**`analyseFiles`** · `packages/memory-store/ts/repo_map/analysis/index.ts:28-42` · function · ×1 files · ×1 uses

```ts
export async function analyseFiles(inputs: readonly AnalysisInput[], context: AnalysisContext): Promise<Map<string, FileAnalysis>>
```

<a id="interface-configPathsFor"></a>

**`configPathsFor`** · `packages/memory-store/ts/repo_map/analysis/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/repo_map/analysis/resolve.ts`](resolve.ts.md#interface-configPathsFor)
