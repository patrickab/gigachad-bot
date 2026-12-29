# `packages/memory-store/ts/repo_map/populate/overview-pass.ts`

Has scouts (read-only agents) write the directory overviews of a populate run, from the deepest level up.

A directory's overview builds on those of its subdirectories, so the depths are worked one after another: the scout jobs of one depth return before the views for the depth above are read.

Consumes:
- The view texts of directories, grouped by their estimated size
- The scout round engine, which runs the jobs and is told how to prepare one and what it missed

Provides:
- Per group the directories written and missed and its scout runs, in run order
- An estimate of the groups for a dry run

Invariants:
- Candidates and views are read anew for each depth, so a parent made stale by a child just written is included and shows the new child text
- A scout may write the overviews of its group's directories only
- A directory counts as written when the map shows a current overview; in a rewrite it must also have a new version

Facts:
- The dry run's estimate adds every ancestor of a directory that needs an overview, because a written child makes its parent stale
- The root is the empty path in the map but is sent to the factory as `.`
- Scouts are told to read only the prepared views and no source
- With a scope, a directory outside it is not written, even an ancestor that a written child made stale

## Directory

- [`packages/memory-store/ts/repo_map/populate/`](../populate.md)

## Imports

- [`packages/memory-store/ts/repo_map/index.ts`](../index.ts.md)
- [`packages/memory-store/ts/repo_map/paths.ts`](../paths.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/directory-views.ts`](../scouting/directory-views.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/measure.ts`](../scouting/measure.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/pack.ts`](../scouting/pack.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/scout-rounds.ts`](../scouting/scout-rounds.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/split.ts`](../scouting/split.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/types.ts`](../scouting/types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/populate/populate.ts`](populate.ts.md)
- [`packages/memory-store/ts/repo_map/populate/report.ts`](report.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OverviewGroupOutcome`](#interface-OverviewGroupOutcome) | interface | ×2 | ×2 | `written`: the directories with a current overview after the pass, under rewrite a new one; `missed`: the others. | `packages/memory-store/ts/repo_map/populate/overview-pass.ts:43-48` |
| [`OverviewGroup`](#interface-OverviewGroup) | interface | ×1 | ×2 | One scout's directories, all of one depth, sorted by path; `index` is 1-based over the whole pass in run order. | `packages/memory-store/ts/repo_map/populate/overview-pass.ts:35-40` |
| [`predictOverviewGroups`](#interface-predictOverviewGroups) | function | ×1 | ×1 | The groups a run would start, estimated from the map as it is now; deepest depth first. | `packages/memory-store/ts/repo_map/populate/overview-pass.ts:104-120` |
| [`writeOverviews`](#interface-writeOverviews) | function | ×1 | ×1 | Outcomes in run order. | `packages/memory-store/ts/repo_map/populate/overview-pass.ts:80-101` |
| [`OverviewPassOptions`](#interface-OverviewPassOptions) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/overview-pass.ts:24-32` |
| [`needsOverview`](#interface-needsOverview) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/overview-pass.ts:50-53` |
| [`predictedOverviewCandidates`](#interface-predictedOverviewCandidates) | function | ×0 | ×0 | The sorted directories a run is expected to ask for, with `isRewrite` all of them. | `packages/memory-store/ts/repo_map/populate/overview-pass.ts:65-77` |

<a id="interface-OverviewGroupOutcome"></a>

**`OverviewGroupOutcome`** · `packages/memory-store/ts/repo_map/populate/overview-pass.ts:43-48` · interface · ×2 files · ×2 uses

```ts
export interface OverviewGroupOutcome
```

`written`: the directories with a current overview after the pass, under rewrite a new one; `missed`: the others.

<a id="interface-OverviewGroup"></a>

**`OverviewGroup`** · `packages/memory-store/ts/repo_map/populate/overview-pass.ts:35-40` · interface · ×1 files · ×2 uses

```ts
export interface OverviewGroup
```

One scout's directories, all of one depth, sorted by path; `index` is 1-based over the whole pass in run order.

<a id="interface-predictOverviewGroups"></a>

**`predictOverviewGroups`** · `packages/memory-store/ts/repo_map/populate/overview-pass.ts:104-120` · function · ×1 files · ×1 uses

```ts
export async function predictOverviewGroups(
  repositoryDir: string,
  targetTokens: number,
  isRewrite: boolean,
  scope: readonly string[],
): Promise<OverviewGroup[]>
```

The groups a run would start, estimated from the map as it is now; deepest depth first.

<a id="interface-writeOverviews"></a>

**`writeOverviews`** · `packages/memory-store/ts/repo_map/populate/overview-pass.ts:80-101` · function · ×1 files · ×1 uses

```ts
export async function writeOverviews(options: OverviewPassOptions): Promise<OverviewGroupOutcome[]>
```

Outcomes in run order.

<a id="interface-OverviewPassOptions"></a>

**`OverviewPassOptions`** · `packages/memory-store/ts/repo_map/populate/overview-pass.ts:24-32` · interface · ×0 files · ×0 uses

```ts
export interface OverviewPassOptions
```

<a id="interface-needsOverview"></a>

**`needsOverview`** · `packages/memory-store/ts/repo_map/populate/overview-pass.ts:50-53` · function · ×0 files · ×0 uses

```ts
export function needsOverview(directory: DirectoryView): boolean
```

<a id="interface-predictedOverviewCandidates"></a>

**`predictedOverviewCandidates`** · `packages/memory-store/ts/repo_map/populate/overview-pass.ts:65-77` · function · ×0 files · ×0 uses

```ts
export function predictedOverviewCandidates(directories: readonly DirectoryView[], isRewrite: boolean): string[]
```

The sorted directories a run is expected to ask for, with `isRewrite` all of them.
