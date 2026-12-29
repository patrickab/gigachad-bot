# `packages/memory-store/ts/repo_map/scouting/measure.ts`

Runs Repomix on a repository's files, counts each file's tokens to group work for scouts, and applies a path scope.

Consumes:
- The `repomix` command on the PATH

Provides:
- Token counts per file, with the files Repomix left out and those over 100,000 tokens listed apart
- The one Repomix run of the scouting kit, used for the token count and for the source pack; a failing run throws naming its activity and stderr
- Whether a path lies in a run's scope

Facts:
- Every run passes `--output` to a path the caller names, else Repomix writes into the repository
- Repomix is started with `env: process.env`, so that a PATH changed at run time finds it

## Directory

- [`packages/memory-store/ts/repo_map/scouting/`](../scouting.md)

## Imports

- [`packages/memory-store/ts/repo_map/paths.ts`](../paths.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/check-pass.ts`](../checks/check-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/decoupling-pass.ts`](../explore/decoupling-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/explain-pass.ts`](../explore/explain-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/workflow-pass.ts`](../explore/workflow-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/overview-pass.ts`](../populate/overview-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/populate.ts`](../populate/populate.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/pack.ts`](pack.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isInScope`](#interface-isInScope) | function | ×6 | ×8 | Whether `path` is one of `scope` or lies below one; an empty scope holds everything. | `packages/memory-store/ts/repo_map/scouting/measure.ts:19-21` |
| [`measureTokens`](#interface-measureTokens) | function | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/scouting/measure.ts:50-71` |
| [`runRepomix`](#interface-runRepomix) | function | ×1 | ×1 | Runs Repomix on `paths` of the repository and returns its stdout; `activity` names the run in the error. | `packages/memory-store/ts/repo_map/scouting/measure.ts:79-102` |
| [`MAX_FILE_TOKENS`](#interface-MAX_FILE_TOKENS) | constant | ×0 | ×0 | A larger file (a notebook with its outputs, a dump) is more than a scout can read whole | `packages/memory-store/ts/repo_map/scouting/measure.ts:16` |
| [`parseTokenCountTree`](#interface-parseTokenCountTree) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/scouting/measure.ts:23-48` |

<a id="interface-isInScope"></a>

**`isInScope`** · `packages/memory-store/ts/repo_map/scouting/measure.ts:19-21` · function · ×6 files · ×8 uses

```ts
export function isInScope(path: string, scope: readonly string[]): boolean
```

Whether `path` is one of `scope` or lies below one; an empty scope holds everything.

<a id="interface-measureTokens"></a>

**`measureTokens`** · `packages/memory-store/ts/repo_map/scouting/measure.ts:50-71` · function · ×2 files · ×2 uses

```ts
export async function measureTokens(
  repositoryDir: string,
  candidatePaths: readonly string[],
  workDirectory: string,
): Promise<Measurement>
```

<a id="interface-runRepomix"></a>

**`runRepomix`** · `packages/memory-store/ts/repo_map/scouting/measure.ts:79-102` · function · ×1 files · ×1 uses

```ts
export async function runRepomix(
  repositoryDir: string,
  paths: readonly string[],
  options: readonly string[],
  outputPath: string,
  activity: string,
): Promise<string>
```

Runs Repomix on `paths` of the repository and returns its stdout; `activity` names the run in the error.

<a id="interface-MAX_FILE_TOKENS"></a>

**`MAX_FILE_TOKENS`** · `packages/memory-store/ts/repo_map/scouting/measure.ts:16` · constant · ×0 files · ×0 uses

```ts
export const MAX_FILE_TOKENS
```

A larger file (a notebook with its outputs, a dump) is more than a scout can read whole

<a id="interface-parseTokenCountTree"></a>

**`parseTokenCountTree`** · `packages/memory-store/ts/repo_map/scouting/measure.ts:23-48` · function · ×0 files · ×0 uses

```ts
export function parseTokenCountTree(output: string): SizedFile[]
```
