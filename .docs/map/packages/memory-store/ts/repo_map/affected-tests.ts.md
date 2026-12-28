# `packages/memory-store/ts/repo_map/affected-tests.ts`

Decides which test files a set of changed files can affect, or answers that all tests must run and why.

Lets a caller run only the tests a change can break instead of the whole suite. It follows the imports that load something at run time backwards from the changed files to the tests that reach them; `test-setups.ts` adds to those imports the files a bun or vitest configuration loads before the tests, which it reads out of the configuration without executing it. It selects and runs no test.

Consumes:
- The working tree's tracked files including tests, unlike the map itself, which leaves tests out
- Resolved imports from the source analysis, with its parse cache, among them the mark of a type-only statement
- Git's comparison of a base commit with the working tree, untracked files included
- The text of `package.json` files, for imports by a repository package's name
- The files each bun and vitest configuration names for a test run, added to the import graph by `test-setups.ts`, which marks a configuration whose files it cannot tell

Provides:
- A sorted list of affected test files, or `all` with a reason: the first changed path, in sorted order, that needs it, else a test configuration whose files cannot be told
- `bySetup`, also beside `all`: the tests whose configuration changed, reaches a changed file, cannot be read or reaches a file parsed with errors; absent when there are none
- The pure decision separately from the reading, so it can be checked on a hand-made graph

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

## Directory

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Imports

- [`packages/memory-store/ts/repo_map/analysis/index.ts`](analysis/index.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/unit.ts`](analysis/languages/unit.ts.md)
- [`packages/memory-store/ts/repo_map/git.ts`](git.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/tree.ts`](module-map/tree.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](notes/read.ts.md)
- [`packages/memory-store/ts/repo_map/test-setups.ts`](test-setups.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/cli/affected-tests.ts`](cli/affected-tests.ts.md)
- [`packages/memory-store/ts/repo_map/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AffectedTests`](#interface-AffectedTests) | type | ×2 | ×1 |  | `packages/memory-store/ts/repo_map/affected-tests.ts:23-26` |
| [`affectedTests`](#interface-affectedTests) | function | ×2 | ×1 |  | `packages/memory-store/ts/repo_map/affected-tests.ts:53-62` |
| [`AffectedTestsRequest`](#interface-AffectedTestsRequest) | interface | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/affected-tests.ts:16-21` |
| [`selectAffectedTests`](#interface-selectAffectedTests) | function | ×0 | ×0 | The test files `changedPaths` can affect in `graph`, or `all` with the reason of the first path in sorted order that… | `packages/memory-store/ts/repo_map/affected-tests.ts:125-137` |

<a id="interface-AffectedTests"></a>

**`AffectedTests`** · `packages/memory-store/ts/repo_map/affected-tests.ts:23-26` · type · ×2 files · ×1 uses

```ts
export type AffectedTests
```

<a id="interface-affectedTests"></a>

**`affectedTests`** · `packages/memory-store/ts/repo_map/affected-tests.ts:53-62` · function · ×2 files · ×1 uses

```ts
export async function affectedTests(
  repositoryDir: string,
  request: AffectedTestsRequest,
  options: Partial<StoreOptions> = {},
): Promise<AffectedTests>
```

<a id="interface-AffectedTestsRequest"></a>

**`AffectedTestsRequest`** · `packages/memory-store/ts/repo_map/affected-tests.ts:16-21` · interface · ×1 files · ×0 uses

```ts
export interface AffectedTestsRequest
```

<a id="interface-selectAffectedTests"></a>

**`selectAffectedTests`** · `packages/memory-store/ts/repo_map/affected-tests.ts:125-137` · function · ×0 files · ×0 uses

```ts
export function selectAffectedTests(graph: ReadonlyMap<string, GraphFile>, changedPaths: Iterable<string>): AffectedTests
```

The test files `changedPaths` can affect in `graph`, or `all` with the reason of the first path in sorted order that needs it.
