# `packages/memory-store/ts/repo_map/affected-tests.ts`

Decides which test files a set of changed files can affect, or answers that all tests must run and why.

Lets a caller run only the tests a change can break instead of the whole suite. It follows imports backwards from the changed files to the tests that reach them. It only selects and runs no test; of the test runners it knows the setup files pytest and vitest load by themselves.

Consumes:
- The working tree's tracked files including tests, unlike the map itself, which leaves tests out
- Resolved imports from the source analysis, with its parse cache
- Git's comparison of a base commit with the working tree, untracked files included

Provides:
- A sorted list of affected test files, or `all` with the reason of the first changed path, in sorted order, that needs it
- The pure decision separately from the reading, so it can be checked on a hand-made graph

Invariants:
- When a changed path is one the import graph cannot judge (outside it, without content, of a language not selected, parsed with errors), the answer is `all`; tests that reach code without a resolved import, such as by a run-time import or a subprocess, are still missed
- Files that parsed with errors count as importing every changed file, because their imports can be lost

Facts:
- Python `__init__.py`, pytest `conftest.py` and `vitest.setup.ts` files run without an import naming them, so they are added as imports: `__init__.py` of the Python files below it, `conftest.py` of the Python tests and `vitest.setup.ts` of the other tests below it
- A changed `__init__.py` or `conftest.py` answers `all`; a changed `vitest.setup.ts` selects the tests below it
- The vitest setup file is recognised only by the name `vitest.setup.ts`; another name is not linked to its tests
- Markdown and text files count as documentation and affect nothing, except test files and `.txt` files whose path holds `requirements` or `constraints`
- A language added to the source analysis answers `all` until it is also added to the selected languages here; Rust answers `all` today
- A changed path outside the graph that does not count as documentation, such as an untracked source file, a lockfile excluded by `.repomapignore` or a deleted file, answers `all`

## Directory

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Imports

- [`packages/memory-store/ts/repo_map/analysis/index.ts`](analysis/index.ts.md)
- [`packages/memory-store/ts/repo_map/analysis/languages/unit.ts`](analysis/languages/unit.ts.md)
- [`packages/memory-store/ts/repo_map/git.ts`](git.ts.md)
- [`packages/memory-store/ts/repo_map/module-map/tree.ts`](module-map/tree.ts.md)
- [`packages/memory-store/ts/repo_map/notes/read.ts`](notes/read.ts.md)
- [`packages/memory-store/ts/repo_map/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/cli/affected-tests.ts`](cli/affected-tests.ts.md)
- [`packages/memory-store/ts/repo_map/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AffectedTests`](#interface-AffectedTests) | type | ×2 | ×1 |  | `packages/memory-store/ts/repo_map/affected-tests.ts:32-34` |
| [`affectedTests`](#interface-affectedTests) | function | ×2 | ×1 | The test files the changed set of `request` can affect in the working tree of `repositoryDir`, or `all` with a reason. | `packages/memory-store/ts/repo_map/affected-tests.ts:62-71` |
| [`AffectedTestsRequest`](#interface-AffectedTestsRequest) | interface | ×1 | ×0 |  | `packages/memory-store/ts/repo_map/affected-tests.ts:25-30` |
| [`GraphFile`](#interface-GraphFile) | interface | ×0 | ×0 | One file of the import graph as the decision needs it. | `packages/memory-store/ts/repo_map/affected-tests.ts:37-44` |
| [`selectAffectedTests`](#interface-selectAffectedTests) | function | ×0 | ×0 | The test files `changedPaths` can affect in `graph`, or `all` with the reason of the first path in sorted order that… | `packages/memory-store/ts/repo_map/affected-tests.ts:99-110` |

<a id="interface-AffectedTests"></a>

**`AffectedTests`** · `packages/memory-store/ts/repo_map/affected-tests.ts:32-34` · type · ×2 files · ×1 uses

```ts
export type AffectedTests
```

<a id="interface-affectedTests"></a>

**`affectedTests`** · `packages/memory-store/ts/repo_map/affected-tests.ts:62-71` · function · ×2 files · ×1 uses

```ts
export async function affectedTests(
  repositoryDir: string,
  request: AffectedTestsRequest,
  options: Partial<StoreOptions> = {},
): Promise<AffectedTests>
```

The test files the changed set of `request` can affect in the working tree of `repositoryDir`, or `all` with a reason.

<a id="interface-AffectedTestsRequest"></a>

**`AffectedTestsRequest`** · `packages/memory-store/ts/repo_map/affected-tests.ts:25-30` · interface · ×1 files · ×0 uses

```ts
export interface AffectedTestsRequest
```

<a id="interface-GraphFile"></a>

**`GraphFile`** · `packages/memory-store/ts/repo_map/affected-tests.ts:37-44` · interface · ×0 files · ×0 uses

```ts
export interface GraphFile
```

One file of the import graph as the decision needs it.

<a id="interface-selectAffectedTests"></a>

**`selectAffectedTests`** · `packages/memory-store/ts/repo_map/affected-tests.ts:99-110` · function · ×0 files · ×0 uses

```ts
export function selectAffectedTests(graph: ReadonlyMap<string, GraphFile>, changedPaths: Iterable<string>): AffectedTests
```

The test files `changedPaths` can affect in `graph`, or `all` with the reason of the first path in sorted order that needs it.
