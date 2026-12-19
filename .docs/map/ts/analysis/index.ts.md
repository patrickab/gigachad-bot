# `ts/analysis/index.ts`

Entry of source analysis: answers per file its definitions, resolved imports, re-exports and name uses.

Two steps per file: extract (text and language unit), done by the parse pool from the cache, on worker threads or on the calling thread, then resolve (extraction, path, context) on the calling thread. Internal to repo-map, not exported from the package entry.

Consumes:
- ts/analysis/cache.ts, pool.ts, resolve.ts, languages/index.ts

Provides:
- analyseFiles(inputs, context) -> Map<path, FileAnalysis>, entries in input order
- languageOf(path) -> LanguageSupport
- configPathsFor(path, files)
- All types of ts/analysis/types.ts

Invariants:
- Never rejects for file content; rejects with grammar_unavailable for an install defect and invalid_setting for a bad REPO_MAP_PARSE_WORKERS
- A file of unknown language gets outcome `no-grammar` and no imports or definitions
- The answer is the same whichever thread extracted a file

## Directory

- [`ts/analysis/`](../analysis.md)

## Imports

- [`ts/analysis/cache.ts`](cache.ts.md)
- [`ts/analysis/languages/index.ts`](languages/index.ts.md)
- [`ts/analysis/pool.ts`](pool.ts.md)
- [`ts/analysis/resolve.ts`](resolve.ts.md)
- [`ts/analysis/types.ts`](types.ts.md)

## Imported by

- [`ts/affected-tests.ts`](../affected-tests.ts.md)
- [`ts/notes/interfaces.ts`](../notes/interfaces.ts.md)
- [`ts/notes/read.ts`](../notes/read.ts.md)
- [`ts/render/pages.ts`](../render/pages.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`languageOf`](#interface-languageOf) | function | ×4 | ×4 |  | `ts/analysis/index.ts:22-24` |
| [`FileAnalysis`](types.ts.md#interface-FileAnalysis) | re-export | ×2 | ×9 | from ts/analysis/types.ts | `ts/analysis/index.ts:20` |
| [`LanguageId`](types.ts.md#interface-LanguageId) | re-export | ×1 | ×1 | from ts/analysis/types.ts | `ts/analysis/index.ts:20` |
| [`NameUse`](types.ts.md#interface-NameUse) | re-export | ×1 | ×1 | from ts/analysis/types.ts | `ts/analysis/index.ts:20` |
| [`ParseOutcome`](types.ts.md#interface-ParseOutcome) | re-export | ×1 | ×1 | from ts/analysis/types.ts | `ts/analysis/index.ts:20` |
| [`analyseFiles`](#interface-analyseFiles) | function | ×1 | ×1 |  | `ts/analysis/index.ts:28-42` |
| [`configPathsFor`](resolve.ts.md#interface-configPathsFor) | re-export | ×1 | ×1 | from ts/analysis/resolve.ts | `ts/analysis/index.ts:26` |

<a id="interface-languageOf"></a>

**`languageOf`** · `ts/analysis/index.ts:22-24` · function · ×4 files · ×4 uses

```ts
export function languageOf(path: string): LanguageSupport
```

<a id="interface-FileAnalysis"></a>

**`FileAnalysis`** · `ts/analysis/index.ts:20` · re-export · ×2 files · ×9 uses

Defined in [`ts/analysis/types.ts`](types.ts.md#interface-FileAnalysis)

<a id="interface-LanguageId"></a>

**`LanguageId`** · `ts/analysis/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`ts/analysis/types.ts`](types.ts.md#interface-LanguageId)

<a id="interface-NameUse"></a>

**`NameUse`** · `ts/analysis/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`ts/analysis/types.ts`](types.ts.md#interface-NameUse)

<a id="interface-ParseOutcome"></a>

**`ParseOutcome`** · `ts/analysis/index.ts:20` · re-export · ×1 files · ×1 uses

Defined in [`ts/analysis/types.ts`](types.ts.md#interface-ParseOutcome)

<a id="interface-analyseFiles"></a>

**`analyseFiles`** · `ts/analysis/index.ts:28-42` · function · ×1 files · ×1 uses

```ts
export async function analyseFiles(inputs: readonly AnalysisInput[], context: AnalysisContext): Promise<Map<string, FileAnalysis>>
```

<a id="interface-configPathsFor"></a>

**`configPathsFor`** · `ts/analysis/index.ts:26` · re-export · ×1 files · ×1 uses

Defined in [`ts/analysis/resolve.ts`](resolve.ts.md#interface-configPathsFor)
