# `packages/memory-store/ts/repo_map/test-setups.ts`

The files the bun and vitest configurations of an import graph name for a test run, added to the graph for…

## Directory

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../plugin-kit.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/grammars.ts`](analysis/grammars.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/index.ts`](analysis/index.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/index.ts`](analysis/languages/index.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/affected-tests.ts`](affected-tests.ts.md)
- [`packages/memory-store/ts/repo_map/usage.ts`](usage.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isScript`](#interface-isScript) | function | ×2 | ×5 |  | `packages/memory-store/ts/repo_map/test-setups.ts:50-53` |
| [`GraphFile`](#interface-GraphFile) | interface | ×1 | ×10 |  | `packages/memory-store/ts/repo_map/test-setups.ts:13-24` |
| [`SCRIPT_LANGUAGES`](#interface-SCRIPT_LANGUAGES) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/test-setups.ts:29` |
| [`TestRunner`](#interface-TestRunner) | type | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/test-setups.ts:11` |
| [`addTestSetups`](#interface-addTestSetups) | function | ×1 | ×1 | Adds to every test configuration of `graph`, and to each script one imports or extends, the files it names for the test… | `packages/memory-store/ts/repo_map/test-setups.ts:71-97` |
| [`configuredRunner`](#interface-configuredRunner) | function | ×1 | ×4 | The runner whose test runs the file `path` configures by its name, or null. | `packages/memory-store/ts/repo_map/test-setups.ts:56-60` |
| [`parsedOrNull`](#interface-parsedOrNull) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/test-setups.ts:62-68` |
| [`PackageImportResolver`](#interface-PackageImportResolver) | type | ×0 | ×0 | The files of the repository that an import by a package's name means, none for a foreign package. | `packages/memory-store/ts/repo_map/test-setups.ts:27` |

<a id="interface-isScript"></a>

**`isScript`** · `packages/memory-store/ts/repo_map/test-setups.ts:50-53` · function · ×2 files · ×5 uses

```ts
export function isScript(path: string): boolean
```

<a id="interface-GraphFile"></a>

**`GraphFile`** · `packages/memory-store/ts/repo_map/test-setups.ts:13-24` · interface · ×1 files · ×10 uses

```ts
export interface GraphFile
```

<a id="interface-SCRIPT_LANGUAGES"></a>

**`SCRIPT_LANGUAGES`** · `packages/memory-store/ts/repo_map/test-setups.ts:29` · constant · ×1 files · ×1 uses

```ts
export const SCRIPT_LANGUAGES: readonly LanguageId[]
```

<a id="interface-TestRunner"></a>

**`TestRunner`** · `packages/memory-store/ts/repo_map/test-setups.ts:11` · type · ×1 files · ×1 uses

```ts
export type TestRunner
```

<a id="interface-addTestSetups"></a>

**`addTestSetups`** · `packages/memory-store/ts/repo_map/test-setups.ts:71-97` · function · ×1 files · ×1 uses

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

**`configuredRunner`** · `packages/memory-store/ts/repo_map/test-setups.ts:56-60` · function · ×1 files · ×4 uses

```ts
export function configuredRunner(path: string): TestRunner | null
```

The runner whose test runs the file `path` configures by its name, or null.

<a id="interface-parsedOrNull"></a>

**`parsedOrNull`** · `packages/memory-store/ts/repo_map/test-setups.ts:62-68` · function · ×1 files · ×1 uses

```ts
export function parsedOrNull(parseText: (text: string) => unknown, text: string): unknown
```

<a id="interface-PackageImportResolver"></a>

**`PackageImportResolver`** · `packages/memory-store/ts/repo_map/test-setups.ts:27` · type · ×0 files · ×0 uses

```ts
export type PackageImportResolver
```

The files of the repository that an import by a package's name means, none for a foreign package.
