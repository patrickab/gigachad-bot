# `ts/analysis/resolve.ts`

Resolves an extraction's imports against the repository's files, producing the final per-file analysis.

Runs on every call and reads nothing but its arguments, so it stays correct when only other files change while the cached extraction is reused.

Consumes:
- Extraction (ts/analysis/extract.ts)
- LanguageUnit.resolution (ts/analysis/languages/unit.ts)
- AnalysisContext files and configs

Provides:
- resolveExtraction, supportOf, configPathsFor

Invariants:
- An import resolves to the first candidate present in `files`; the importing file is dropped from the result
- Re-exports and name uses come only from imports resolving to exactly one file; hand-on statements give no name uses
- With submoduleSpecifier, a name that is a module file leaves its statement for a whole-module record
- Definitions are sorted by start line then name, the first definition of a name wins
- A unit without resolution gives no edges

## Directory

- [`ts/analysis/`](../analysis.md)

## Imports

- [`ts/analysis/extract.ts`](extract.ts.md)
- [`ts/analysis/languages/index.ts`](languages/index.ts.md)
- [`ts/analysis/languages/unit.ts`](languages/unit.ts.md)
- [`ts/analysis/types.ts`](types.ts.md)

## Imported by

- [`ts/analysis/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`configPathsFor`](#interface-configPathsFor) | function | ×2 | ×1 | The config files whose content the import resolution of `path` needs. | `ts/analysis/resolve.ts:26-28` |
| [`resolveExtraction`](#interface-resolveExtraction) | function | ×1 | ×1 |  | `ts/analysis/resolve.ts:30-51` |
| [`supportOf`](#interface-supportOf) | function | ×1 | ×2 |  | `ts/analysis/resolve.ts:20-23` |

<a id="interface-configPathsFor"></a>

**`configPathsFor`** · `ts/analysis/resolve.ts:26-28` · function · ×2 files · ×1 uses

```ts
export function configPathsFor(path: string, files: ReadonlySet<string>): string[]
```

The config files whose content the import resolution of `path` needs.

<a id="interface-resolveExtraction"></a>

**`resolveExtraction`** · `ts/analysis/resolve.ts:30-51` · function · ×1 files · ×1 uses

```ts
export function resolveExtraction(path: string, unit: LanguageUnit, extraction: Extraction, context: AnalysisContext): FileAnalysis
```

<a id="interface-supportOf"></a>

**`supportOf`** · `ts/analysis/resolve.ts:20-23` · function · ×1 files · ×2 uses

```ts
export function supportOf(unit: LanguageUnit | null): LanguageSupport
```
