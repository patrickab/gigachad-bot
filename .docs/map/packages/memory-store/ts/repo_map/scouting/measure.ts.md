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
| [`isInScope`](#interface-isInScope) | function | ×6 | ×8 | Whether `path` is one of `scope` or lies below one; an empty scope holds everything. | `packages/memory-store/ts/repo_map/scouting/measure.ts:18-20` |
| [`measureTokens`](#interface-measureTokens) | function | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/scouting/measure.ts:54-75` |
| [`MAX_FILE_TOKENS`](#interface-MAX_FILE_TOKENS) | constant | ×0 | ×0 | A larger file (a notebook with its outputs, a dump) is more than a scout can read whole | `packages/memory-store/ts/repo_map/scouting/measure.ts:15` |
| [`parseTokenCountTree`](#interface-parseTokenCountTree) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/scouting/measure.ts:27-52` |

<a id="interface-isInScope"></a>

**`isInScope`** · `packages/memory-store/ts/repo_map/scouting/measure.ts:18-20` · function · ×6 files · ×8 uses

```ts
export function isInScope(path: string, scope: readonly string[]): boolean
```

Whether `path` is one of `scope` or lies below one; an empty scope holds everything.

<a id="interface-measureTokens"></a>

**`measureTokens`** · `packages/memory-store/ts/repo_map/scouting/measure.ts:54-75` · function · ×2 files · ×2 uses

```ts
export async function measureTokens(
  repositoryDir: string,
  candidatePaths: readonly string[],
  workDirectory: string,
): Promise<Measurement>
```

<a id="interface-MAX_FILE_TOKENS"></a>

**`MAX_FILE_TOKENS`** · `packages/memory-store/ts/repo_map/scouting/measure.ts:15` · constant · ×0 files · ×0 uses

```ts
export const MAX_FILE_TOKENS
```

A larger file (a notebook with its outputs, a dump) is more than a scout can read whole

<a id="interface-parseTokenCountTree"></a>

**`parseTokenCountTree`** · `packages/memory-store/ts/repo_map/scouting/measure.ts:27-52` · function · ×0 files · ×0 uses

```ts
export function parseTokenCountTree(output: string): SizedFile[]
```
