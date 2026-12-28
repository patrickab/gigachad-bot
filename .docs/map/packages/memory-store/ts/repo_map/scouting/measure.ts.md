# `packages/memory-store/ts/repo_map/scouting/measure.ts`

Measures how many tokens each file takes, to group files for scouts, and applies a run's path scope.

Consumes:
- The `repomix` command on the PATH

Provides:
- Token counts per file, with the files Repomix left out and those over 100,000 tokens listed apart

Facts:
- Repomix gets `--output` into the work directory, else it writes into the repository
- It is started with `env: process.env`, so that a PATH changed at run time finds it

## Directory

- [`packages/memory-store/ts/repo_map/scouting/`](../scouting.md)

## Imports

- [`packages/memory-store/ts/repo_map/scouting/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/check-pass.ts`](../checks/check-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/decoupling-pass.ts`](../explore/decoupling-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/explain-pass.ts`](../explore/explain-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/workflow-pass.ts`](../explore/workflow-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/overview-pass.ts`](../populate/overview-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/populate.ts`](../populate/populate.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isInScope`](#interface-isInScope) | function | ×6 | ×8 | Whether `path` is one of `scope` or lies below one; an empty scope holds everything. | `packages/memory-store/ts/repo_map/scouting/measure.ts:27-29` |
| [`measureTokens`](#interface-measureTokens) | function | ×2 | ×2 | Runs Repomix over exactly `candidatePaths`; a candidate absent from the tree is `skipped`. | `packages/memory-store/ts/repo_map/scouting/measure.ts:65-85` |
| [`MAX_FILE_TOKENS`](#interface-MAX_FILE_TOKENS) | constant | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/scouting/measure.ts:24` |
| [`parseTokenCountTree`](#interface-parseTokenCountTree) | function | ×0 | ×0 | Pure: the files of Repomix's token count tree with their counts. | `packages/memory-store/ts/repo_map/scouting/measure.ts:37-62` |

<a id="interface-isInScope"></a>

**`isInScope`** · `packages/memory-store/ts/repo_map/scouting/measure.ts:27-29` · function · ×6 files · ×8 uses

```ts
export function isInScope(path: string, scope: readonly string[]): boolean
```

Whether `path` is one of `scope` or lies below one; an empty scope holds everything.

<a id="interface-measureTokens"></a>

**`measureTokens`** · `packages/memory-store/ts/repo_map/scouting/measure.ts:65-85` · function · ×2 files · ×2 uses

```ts
export async function measureTokens(
  repositoryDir: string,
  candidatePaths: readonly string[],
  workDirectory: string,
): Promise<Measurement>
```

Runs Repomix over exactly `candidatePaths`; a candidate absent from the tree is `skipped`.

<a id="interface-MAX_FILE_TOKENS"></a>

**`MAX_FILE_TOKENS`** · `packages/memory-store/ts/repo_map/scouting/measure.ts:24` · constant · ×0 files · ×0 uses

```ts
export const MAX_FILE_TOKENS
```

<a id="interface-parseTokenCountTree"></a>

**`parseTokenCountTree`** · `packages/memory-store/ts/repo_map/scouting/measure.ts:37-62` · function · ×0 files · ×0 uses

```ts
export function parseTokenCountTree(output: string): SizedFile[]
```

Pure: the files of Repomix's token count tree with their counts.
