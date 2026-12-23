# `packages/memory-store/ts/repo_map/affected-tests.ts`

Affected tests: which test files a set of changed paths can affect, or `all` with one reason (contract…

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
