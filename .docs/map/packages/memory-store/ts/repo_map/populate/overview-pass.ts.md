# `packages/memory-store/ts/repo_map/populate/overview-pass.ts`

Has scouts (read-only agents) write the directory overviews of a populate run, from the deepest level up.

This is the second half of filling the map, after the file notes. A directory's overview builds on those of its subdirectories, so each depth starts only when every scout of the one below has ended or the engine gave up waiting for it, and the texts written there can be shown to the next writers.

Consumes:
- The view texts of directories and their grouping by size
- The scout engine, which calls the factory and handles concurrency and the retry

Provides:
- Per group the directories written and missed, in run order
- An estimate of the groups for a dry run

Invariants:
- Candidates and views are read anew for each depth, so a parent made stale by a child just written is included and shows the new child text
- Of the overviews a scout may write only those of its group's directories; its file notes are not limited
- A directory counts as written when the map shows a structured, current overview; in a rewrite it must also have a new version

Facts:
- A free-prose overview counts as missing, like a stale one
- The dry run's estimate adds every ancestor of a directory that needs an overview, because a written child makes its parent stale
- The root is the empty path in the map but is sent to the factory as "."
- Scouts are told to read only the prepared views and no source
- With a scope, ancestors outside it are not rewritten, even when a written child makes them stale

## Directory

- [`packages/memory-store/ts/repo_map/populate/`](../populate.md)

## Imports

- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/populate/measure.ts`](measure.ts.md)
- [`packages/memory-store/ts/repo_map/populate/overview-views.ts`](overview-views.ts.md)
- [`packages/memory-store/ts/repo_map/populate/pack.ts`](pack.ts.md)
- [`packages/memory-store/ts/repo_map/populate/scout-rounds.ts`](scout-rounds.ts.md)
- [`packages/memory-store/ts/repo_map/populate/types.ts`](types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/populate/populate.ts`](populate.ts.md)
- [`packages/memory-store/ts/repo_map/populate/report.ts`](report.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OverviewGroupOutcome`](#interface-OverviewGroupOutcome) | interface | ×2 | ×3 | written: the group's directories with a structured, current overview after the pass (under isRewrite: also a new… | `packages/memory-store/ts/repo_map/populate/overview-pass.ts:46-51` |
| [`predictOverviewGroups`](#interface-predictOverviewGroups) | function | ×1 | ×1 | The groups a run would start, estimated from the map as it is now (for --dry-run); deepest depth first. | `packages/memory-store/ts/repo_map/populate/overview-pass.ts:77-93` |
| [`writeOverviews`](#interface-writeOverviews) | function | ×1 | ×1 | Runs the pass, deepest depth first; outcomes in run order. | `packages/memory-store/ts/repo_map/populate/overview-pass.ts:54-74` |
| [`OverviewPassOptions`](#interface-OverviewPassOptions) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/overview-pass.ts:35-43` |

<a id="interface-OverviewGroupOutcome"></a>

**`OverviewGroupOutcome`** · `packages/memory-store/ts/repo_map/populate/overview-pass.ts:46-51` · interface · ×2 files · ×3 uses

```ts
export interface OverviewGroupOutcome
```

written: the group's directories with a structured, current overview after the pass (under isRewrite: also a new version); missed: the others.

<a id="interface-predictOverviewGroups"></a>

**`predictOverviewGroups`** · `packages/memory-store/ts/repo_map/populate/overview-pass.ts:77-93` · function · ×1 files · ×1 uses

```ts
export async function predictOverviewGroups(
  repositoryDir: string,
  targetTokens: number,
  isRewrite: boolean,
  scope: readonly string[],
): Promise<OverviewGroup[]>
```

The groups a run would start, estimated from the map as it is now (for --dry-run); deepest depth first.

<a id="interface-writeOverviews"></a>

**`writeOverviews`** · `packages/memory-store/ts/repo_map/populate/overview-pass.ts:54-74` · function · ×1 files · ×1 uses

```ts
export async function writeOverviews(options: OverviewPassOptions): Promise<OverviewGroupOutcome[]>
```

Runs the pass, deepest depth first; outcomes in run order.

<a id="interface-OverviewPassOptions"></a>

**`OverviewPassOptions`** · `packages/memory-store/ts/repo_map/populate/overview-pass.ts:35-43` · interface · ×0 files · ×0 uses

```ts
export interface OverviewPassOptions
```
