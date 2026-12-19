# `ts/affected-tests.ts`

Decides which test files a set of changed paths can affect, or answers `all` with one reason.

Selection only: it runs no test and knows no runner. It builds the import graph of the working tree (test files included) from the analysis, walks importers of the changed files, and falls back to `all` wherever the graph cannot tell, so a wrong answer costs a slower gate, never a missed test.

Consumes:
- changedPathsSince of ts/git.ts
- readGraphFiles and isTestFile of ts/module-map/tree.ts
- readTreeAnalyses of ts/notes/read.ts
- languageOf of ts/analysis

Provides:
- affectedTests(repositoryDir, request, options)
- selectAffectedTests, the pure decision over a graph and a changed set
- Types AffectedTests, AffectedTestsRequest, GraphFile

Invariants:
- Changed paths are examined in sorted order; the first needing `all` supplies the reason
- Documentation (.docs/, .md, .markdown, .txt except pip manifests and test files) never affects tests
- `all` for: path not in graph, no content, unknown language, language other than typescript/tsx/javascript/jsx/python, __init__.py or conftest.py, parse errors
- A graph file parsed with errors counts as importing every changed file

State:
- Creates nothing but the checkout record and the parse cache

## Directory

- [`ts/`](../ts.md)

## Imports

- [`ts/analysis/index.ts`](analysis/index.ts.md)
- [`ts/git.ts`](git.ts.md)
- [`ts/module-map/tree.ts`](module-map/tree.ts.md)
- [`ts/notes/read.ts`](notes/read.ts.md)
- [`ts/types.ts`](types.ts.md)

## Imported by

- [`ts/cli/affected-tests.ts`](cli/affected-tests.ts.md)
- [`ts/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AffectedTests`](#interface-AffectedTests) | type | ×2 | ×1 |  | `ts/affected-tests.ts:29-31` |
| [`affectedTests`](#interface-affectedTests) | function | ×2 | ×1 | The test files the changed set of `request` can affect in the working tree of `repositoryDir`, or `all` with a reason. | `ts/affected-tests.ts:55-64` |
| [`AffectedTestsRequest`](#interface-AffectedTestsRequest) | interface | ×1 | ×0 |  | `ts/affected-tests.ts:22-27` |
| [`GraphFile`](#interface-GraphFile) | interface | ×0 | ×0 | One file of the import graph as the decision needs it. | `ts/affected-tests.ts:34-41` |
| [`selectAffectedTests`](#interface-selectAffectedTests) | function | ×0 | ×0 | The test files `changedPaths` can affect in `graph`, or `all` with the reason of the first path in sorted order that… | `ts/affected-tests.ts:92-103` |

<a id="interface-AffectedTests"></a>

**`AffectedTests`** · `ts/affected-tests.ts:29-31` · type · ×2 files · ×1 uses

```ts
export type AffectedTests
```

<a id="interface-affectedTests"></a>

**`affectedTests`** · `ts/affected-tests.ts:55-64` · function · ×2 files · ×1 uses

```ts
export async function affectedTests(
  repositoryDir: string,
  request: AffectedTestsRequest,
  options: Partial<StoreOptions> = {},
): Promise<AffectedTests>
```

The test files the changed set of `request` can affect in the working tree of `repositoryDir`, or `all` with a reason.

<a id="interface-AffectedTestsRequest"></a>

**`AffectedTestsRequest`** · `ts/affected-tests.ts:22-27` · interface · ×1 files · ×0 uses

```ts
export interface AffectedTestsRequest
```

<a id="interface-GraphFile"></a>

**`GraphFile`** · `ts/affected-tests.ts:34-41` · interface · ×0 files · ×0 uses

```ts
export interface GraphFile
```

One file of the import graph as the decision needs it.

<a id="interface-selectAffectedTests"></a>

**`selectAffectedTests`** · `ts/affected-tests.ts:92-103` · function · ×0 files · ×0 uses

```ts
export function selectAffectedTests(graph: ReadonlyMap<string, GraphFile>, changedPaths: Iterable<string>): AffectedTests
```

The test files `changedPaths` can affect in `graph`, or `all` with the reason of the first path in sorted order that needs it.
