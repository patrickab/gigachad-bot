# `packages/memory-store/ts/repo_map/analysis/resolve.ts`

Maps the imports found in a file to files of the repository and builds the file's final analysis.

Parsing yields imports as text; this step decides which file each one means, following the rules of the file's language. Its result feeds the map's dependency edges, re-exports and use counts. It runs on every read because the answer changes when files appear or vanish.

Consumes:
- The per-file extraction, the language's candidate paths for a specifier, and the set of existing files

Provides:
- Import records with the file each import means, none for an external module
- Which config files a path's import resolution needs

Invariants:
- It reads nothing but its arguments: a config missing from the context counts as absent
- The first candidate that exists wins; a file never resolves to itself, and later candidates are not tried instead

Facts:
- Candidates are read only up to the first that exists, since this runs for every import on every read: a language with long candidate lists yields them lazily
- Re-exports and use counts of imported names exist only for imports that resolve to a file; counts of members reached through a module binding stay on an unresolved import's record too
- An imported name that is itself a module with a file in the repository (Python `from pkg import a`) becomes its own whole-module record at the same line
- When a file defines a name twice, only the first definition is kept

## Directory

- [`packages/memory-store/ts/repo_map/analysis/`](../analysis.md)

## Imports

- [`packages/memory-store/ts/repo_map/analysis/extract.ts`](extract.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/index.ts`](languages/index.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/unit.ts`](languages/unit.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/analysis/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`configPathsFor`](#interface-configPathsFor) | function | ×2 | ×1 | The config files whose content the import resolution of `path` needs. | `packages/memory-store/ts/repo_map/analysis/resolve.ts:26-28` |
| [`resolveExtraction`](#interface-resolveExtraction) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/analysis/resolve.ts:30-50` |
| [`supportOf`](#interface-supportOf) | function | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/analysis/resolve.ts:20-23` |

<a id="interface-configPathsFor"></a>

**`configPathsFor`** · `packages/memory-store/ts/repo_map/analysis/resolve.ts:26-28` · function · ×2 files · ×1 uses

```ts
export function configPathsFor(path: string, files: ReadonlySet<string>): string[]
```

The config files whose content the import resolution of `path` needs.

<a id="interface-resolveExtraction"></a>

**`resolveExtraction`** · `packages/memory-store/ts/repo_map/analysis/resolve.ts:30-50` · function · ×1 files · ×1 uses

```ts
export function resolveExtraction(path: string, unit: LanguageUnit, extraction: Extraction, context: AnalysisContext): FileAnalysis
```

<a id="interface-supportOf"></a>

**`supportOf`** · `packages/memory-store/ts/repo_map/analysis/resolve.ts:20-23` · function · ×1 files · ×2 uses

```ts
export function supportOf(unit: LanguageUnit | null): LanguageSupport
```
