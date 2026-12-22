# `packages/memory-store/ts/repo_map/analysis/resolve.ts`

Resolution: extraction + path + context -> FileAnalysis. Runs on every call; reads nothing but its arguments.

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
| [`resolveExtraction`](#interface-resolveExtraction) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/analysis/resolve.ts:30-51` |
| [`supportOf`](#interface-supportOf) | function | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/analysis/resolve.ts:20-23` |

<a id="interface-configPathsFor"></a>

**`configPathsFor`** · `packages/memory-store/ts/repo_map/analysis/resolve.ts:26-28` · function · ×2 files · ×1 uses

```ts
export function configPathsFor(path: string, files: ReadonlySet<string>): string[]
```

The config files whose content the import resolution of `path` needs.

<a id="interface-resolveExtraction"></a>

**`resolveExtraction`** · `packages/memory-store/ts/repo_map/analysis/resolve.ts:30-51` · function · ×1 files · ×1 uses

```ts
export function resolveExtraction(path: string, unit: LanguageUnit, extraction: Extraction, context: AnalysisContext): FileAnalysis
```

<a id="interface-supportOf"></a>

**`supportOf`** · `packages/memory-store/ts/repo_map/analysis/resolve.ts:20-23` · function · ×1 files · ×2 uses

```ts
export function supportOf(unit: LanguageUnit | null): LanguageSupport
```
