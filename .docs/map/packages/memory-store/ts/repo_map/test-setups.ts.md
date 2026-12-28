# `packages/memory-store/ts/repo_map/test-setups.ts`

The files the bun and vitest configurations of an import graph name for a test run, added to the graph for…

## Directory

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Imports

- [`packages/memory-store/ts/repo_map/analysis/grammars.ts`](analysis/grammars.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/index.ts`](analysis/index.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/index.ts`](analysis/languages/index.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/affected-tests.ts`](affected-tests.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`GraphFile`](#interface-GraphFile) | interface | ×1 | ×10 |  | `packages/memory-store/ts/repo_map/test-setups.ts:12-23` |
| [`SCRIPT_LANGUAGES`](#interface-SCRIPT_LANGUAGES) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/test-setups.ts:28` |
| [`TestRunner`](#interface-TestRunner) | type | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/test-setups.ts:10` |
| [`addTestSetups`](#interface-addTestSetups) | function | ×1 | ×1 | Adds to every test configuration of `graph`, and to each script one imports or extends, the files it names for the test… | `packages/memory-store/ts/repo_map/test-setups.ts:74-100` |
| [`configuredRunner`](#interface-configuredRunner) | function | ×1 | ×4 | The runner whose test runs the file `path` configures by its name, or null. | `packages/memory-store/ts/repo_map/test-setups.ts:55-59` |
| [`isRecord`](#interface-isRecord) | function | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/test-setups.ts:69-71` |
| [`isScript`](#interface-isScript) | function | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/test-setups.ts:49-52` |
| [`parsedOrNull`](#interface-parsedOrNull) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/test-setups.ts:61-67` |
| [`PackageImportResolver`](#interface-PackageImportResolver) | type | ×0 | ×0 | The files of the repository that an import by a package's name means, none for a foreign package. | `packages/memory-store/ts/repo_map/test-setups.ts:26` |

<a id="interface-GraphFile"></a>

**`GraphFile`** · `packages/memory-store/ts/repo_map/test-setups.ts:12-23` · interface · ×1 files · ×10 uses

```ts
export interface GraphFile
```

<a id="interface-SCRIPT_LANGUAGES"></a>

**`SCRIPT_LANGUAGES`** · `packages/memory-store/ts/repo_map/test-setups.ts:28` · constant · ×1 files · ×1 uses

```ts
export const SCRIPT_LANGUAGES: readonly LanguageId[]
```

<a id="interface-TestRunner"></a>

**`TestRunner`** · `packages/memory-store/ts/repo_map/test-setups.ts:10` · type · ×1 files · ×1 uses

```ts
export type TestRunner
```

<a id="interface-addTestSetups"></a>

**`addTestSetups`** · `packages/memory-store/ts/repo_map/test-setups.ts:74-100` · function · ×1 files · ×1 uses

```ts
export async function addTestSetups(
  graph: Map<string, GraphFile>,
  analyses: ReadonlyMap<string, FileAnalysis>,
  resolvePackageImport: PackageImportResolver,
  readText: (path: string) => Promise<string>,
): Promise<void>
```

Adds to every test configuration of `graph`, and to each script one imports or extends, the files it names for the test run.

<a id="interface-configuredRunner"></a>

**`configuredRunner`** · `packages/memory-store/ts/repo_map/test-setups.ts:55-59` · function · ×1 files · ×4 uses

```ts
export function configuredRunner(path: string): TestRunner | null
```

The runner whose test runs the file `path` configures by its name, or null.

<a id="interface-isRecord"></a>

**`isRecord`** · `packages/memory-store/ts/repo_map/test-setups.ts:69-71` · function · ×1 files · ×2 uses

```ts
export function isRecord(value: unknown): value is Record<string, unknown>
```

<a id="interface-isScript"></a>

**`isScript`** · `packages/memory-store/ts/repo_map/test-setups.ts:49-52` · function · ×1 files · ×2 uses

```ts
export function isScript(path: string): boolean
```

<a id="interface-parsedOrNull"></a>

**`parsedOrNull`** · `packages/memory-store/ts/repo_map/test-setups.ts:61-67` · function · ×1 files · ×1 uses

```ts
export function parsedOrNull(parseText: (text: string) => unknown, text: string): unknown
```

<a id="interface-PackageImportResolver"></a>

**`PackageImportResolver`** · `packages/memory-store/ts/repo_map/test-setups.ts:26` · type · ×0 files · ×0 uses

```ts
export type PackageImportResolver
```

The files of the repository that an import by a package's name means, none for a foreign package.
