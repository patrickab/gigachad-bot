# `packages/memory-store/ts/repo_map/analysis/languages/test-support.ts`

Test helpers that analyse one source file and read its imports, used names and definitions for the language tests.

Consumes:
- The source analysis of repo-map (`analyseFiles`)

Provides:
- Analysis of a given content as if it lay in a given file tree, without files on disk
- Sorted, deduplicated import targets and the names taken from each

Facts:
- `definitionIn` does not fail for a missing definition: it answers kind `unknown` with line null
- `usesOf` passes no configuration files, unlike `analyse` and `edgesOf`

## Directory

- [`packages/memory-store/ts/repo_map/analysis/languages/`](../languages.md)

## Imports

- [`packages/memory-store/ts/repo_map/analysis/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`NO_CONFIGS`](#interface-NO_CONFIGS) | constant | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/analysis/languages/test-support.ts:4` |
| [`analyse`](#interface-analyse) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/analysis/languages/test-support.ts:6-10` |
| [`definitionIn`](#interface-definitionIn) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/analysis/languages/test-support.ts:30-34` |
| [`edgesOf`](#interface-edgesOf) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/analysis/languages/test-support.ts:12-15` |
| [`usesOf`](#interface-usesOf) | function | ×0 | ×0 | The names taken from each imported file. | `packages/memory-store/ts/repo_map/analysis/languages/test-support.ts:18-28` |

<a id="interface-NO_CONFIGS"></a>

**`NO_CONFIGS`** · `packages/memory-store/ts/repo_map/analysis/languages/test-support.ts:4` · constant · ×0 files · ×0 uses

```ts
export const NO_CONFIGS
```

<a id="interface-analyse"></a>

**`analyse`** · `packages/memory-store/ts/repo_map/analysis/languages/test-support.ts:6-10` · function · ×0 files · ×0 uses

```ts
export async function analyse(path: string, content: string, files: string[] = [], configs = NO_CONFIGS): Promise<FileAnalysis>
```

<a id="interface-definitionIn"></a>

**`definitionIn`** · `packages/memory-store/ts/repo_map/analysis/languages/test-support.ts:30-34` · function · ×0 files · ×0 uses

```ts
export function definitionIn(analysis: FileAnalysis, name: string): Pick<Definition, "kind" | "signature" | "documentation"> & { line: number | null }
```

<a id="interface-edgesOf"></a>

**`edgesOf`** · `packages/memory-store/ts/repo_map/analysis/languages/test-support.ts:12-15` · function · ×0 files · ×0 uses

```ts
export async function edgesOf(path: string, content: string, files: string[], configs = NO_CONFIGS): Promise<string[]>
```

<a id="interface-usesOf"></a>

**`usesOf`** · `packages/memory-store/ts/repo_map/analysis/languages/test-support.ts:18-28` · function · ×0 files · ×0 uses

```ts
export async function usesOf(path: string, content: string, files: string[]): Promise<{ path: string; names: string[] }[]>
```

The names taken from each imported file.
