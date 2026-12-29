# `packages/memory-store/ts/repo_map/affected-tests.ts`

Decides which test files a set of changed files can affect, or answers that all tests must run and why.

Lets a caller run only the tests a change can break instead of the whole suite. It follows the imports that load something at run time backwards from the changed files to the tests that reach them; `test-setups.ts` adds to those imports the files a bun or vitest configuration loads before the tests, which it reads out of the configuration without executing it. It selects and runs no test; the import graph it builds and its backward walk also serve the file usage of `usage.ts`.

Consumes:
- The tracked files including tests, of the working tree or of a commit, unlike the map itself, which leaves tests out
- Resolved imports from the source analysis, with its parse cache, among them the mark of a type-only statement
- Git's comparison of a base commit with the working tree, untracked files included
- The text of `package.json` files, for imports by a repository package's name
- The files each bun and vitest configuration names for a test run, added to the import graph by `test-setups.ts`, which marks a configuration whose files it cannot tell

Provides:
- A sorted list of affected test files, or `all` with a reason: the first changed path, in sorted order, that needs it, else a test configuration whose files cannot be told
- `bySetup`, also beside `all`: the tests whose configuration changed, reaches a changed file, cannot be read or reaches a file parsed with errors; absent when there are none
- The pure decision separately from the reading, so it can be checked on a hand-made graph
- The import graph of the working tree or of a commit, with its analyses and the file a repository package's `exports` name for a specifier

Invariants:
- When a changed path is one the import graph cannot judge (outside it, without content, of a language not selected, a test configuration, parsed with errors), the answer is `all`; tests that reach code without a resolved import, such as by a run-time import or a subprocess, are still missed
- Files that parsed with errors count as importing every changed file, because their imports can be lost
- A configuration that names a file by an expression other than a literal or a plain path-building call, or a file path that is not tracked, turns every answer with a non-documentation change into `all`

Facts:
- An `import type` or `export type` statement is no edge, because it loads nothing when a test runs; the analysis flags only a statement-wide `type` keyword
- Python `__init__.py`, pytest `conftest.py` and `vitest.setup.ts` files run without an import naming them, so they are added as imports: `__init__.py` of the Python files below it, `conftest.py` of the Python tests and `vitest.setup.ts` of the other tests below it
- A changed `__init__.py` or `conftest.py` answers `all`; a changed `vitest.setup.ts` selects the tests below it
- A test counts as importing the bun and vitest configurations in the folders above it: one importing `bun:test` takes no vitest one, one importing `vitest` below a vitest configuration no `bunfig.toml`
- A script import that resolves to no file but names a repository package reaches the file its `exports` give, or every file of that package when they give none
- Markdown and text files count as documentation and affect nothing, except test files and `.txt` files whose path holds `requirements` or `constraints`
- A language added to the source analysis answers `all` until it is also selected: a script language in the list in `test-setups.ts`, any other here; Rust answers `all` today
- A changed path outside the graph that does not count as documentation, such as an untracked source file, a lockfile excluded by `.repomapignore` or a deleted file, answers `all`
- Test selection judges the working tree; only other readers of the graph ask for a commit, where each `package.json` or configuration text is read by a git call of its own

## Directory

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../plugin-kit.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/index.ts`](analysis/index.ts.md)
- [`packages/memory-store/ts/repo_map/git.ts`](git.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/tree.ts`](module-map/tree.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](notes/read.ts.md)
- [`packages/memory-store/ts/repo_map/notes/types.ts`](notes/types.ts.md)
- [`packages/memory-store/ts/repo_map/paths.ts`](paths.ts.md)
- [`packages/memory-store/ts/repo_map/test-setups.ts`](test-setups.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/cli/affected-tests.ts`](cli/affected-tests.ts.md)
- [`packages/memory-store/ts/repo_map/usage.ts`](usage.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AffectedTests`](#interface-AffectedTests) | type | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/affected-tests.ts:25-28` |
| [`ImportGraph`](#interface-ImportGraph) | interface | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/affected-tests.ts:30-37` |
| [`affectedTests`](#interface-affectedTests) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/affected-tests.ts:64-73` |
| [`filesReaching`](#interface-filesReaching) | function | ×1 | ×1 | `startPaths` and every file that loads one of them, directly or indirectly. | `packages/memory-store/ts/repo_map/affected-tests.ts:276-287` |
| [`loadersByPath`](#interface-loadersByPath) | function | ×1 | ×1 | For each file the files that load it directly: by an import, or as a setup or configuration of a test. | `packages/memory-store/ts/repo_map/affected-tests.ts:255-273` |
| [`readImportGraph`](#interface-readImportGraph) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/affected-tests.ts:80-105` |
| [`testConfigurations`](#interface-testConfigurations) | function | ×1 | ×1 | The bun and vitest configurations each test of `graph` may run with: those above it, unless it imports the other runner. | `packages/memory-store/ts/repo_map/affected-tests.ts:187-205` |
| [`AffectedTestsRequest`](#interface-AffectedTestsRequest) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/affected-tests.ts:18-23` |
| [`selectAffectedTests`](#interface-selectAffectedTests) | function | ×0 | ×0 | The test files `changedPaths` can affect in `graph`, or `all` with the reason of the first path in sorted order that… | `packages/memory-store/ts/repo_map/affected-tests.ts:153-166` |

<a id="interface-AffectedTests"></a>

**`AffectedTests`** · `packages/memory-store/ts/repo_map/affected-tests.ts:25-28` · type · ×1 files · ×1 uses

```ts
export type AffectedTests
```

<a id="interface-ImportGraph"></a>

**`ImportGraph`** · `packages/memory-store/ts/repo_map/affected-tests.ts:30-37` · interface · ×1 files · ×2 uses

```ts
export interface ImportGraph
```

<a id="interface-affectedTests"></a>

**`affectedTests`** · `packages/memory-store/ts/repo_map/affected-tests.ts:64-73` · function · ×1 files · ×1 uses

```ts
export async function affectedTests(
  repositoryDir: string,
  request: AffectedTestsRequest,
  options: Partial<StoreOptions> = {},
): Promise<AffectedTests>
```

<a id="interface-filesReaching"></a>

**`filesReaching`** · `packages/memory-store/ts/repo_map/affected-tests.ts:276-287` · function · ×1 files · ×1 uses

```ts
export function filesReaching(importersByPath: ReadonlyMap<string, readonly string[]>, startPaths: readonly string[]): Set<string>
```

`startPaths` and every file that loads one of them, directly or indirectly.

<a id="interface-loadersByPath"></a>

**`loadersByPath`** · `packages/memory-store/ts/repo_map/affected-tests.ts:255-273` · function · ×1 files · ×1 uses

```ts
export function loadersByPath(
  graph: ReadonlyMap<string, GraphFile>,
  configurationsByTest: ReadonlyMap<string, readonly string[]>,
): Map<string, string[]>
```

For each file the files that load it directly: by an import, or as a setup or configuration of a test.

<a id="interface-readImportGraph"></a>

**`readImportGraph`** · `packages/memory-store/ts/repo_map/affected-tests.ts:80-105` · function · ×1 files · ×1 uses

```ts
export async function readImportGraph(repositoryDir: string, options: NotesReadOptions = {}): Promise<ImportGraph>
```

<a id="interface-testConfigurations"></a>

**`testConfigurations`** · `packages/memory-store/ts/repo_map/affected-tests.ts:187-205` · function · ×1 files · ×1 uses

```ts
export function testConfigurations(graph: ReadonlyMap<string, GraphFile>): Map<string, string[]>
```

The bun and vitest configurations each test of `graph` may run with: those above it, unless it imports the other runner.

<a id="interface-AffectedTestsRequest"></a>

**`AffectedTestsRequest`** · `packages/memory-store/ts/repo_map/affected-tests.ts:18-23` · interface · ×0 files · ×0 uses

```ts
export interface AffectedTestsRequest
```

<a id="interface-selectAffectedTests"></a>

**`selectAffectedTests`** · `packages/memory-store/ts/repo_map/affected-tests.ts:153-166` · function · ×0 files · ×0 uses

```ts
export function selectAffectedTests(graph: ReadonlyMap<string, GraphFile>, changedPaths: Iterable<string>): AffectedTests
```

The test files `changedPaths` can affect in `graph`, or `all` with the reason of the first path in sorted order that needs it.
