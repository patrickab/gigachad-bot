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
| [`OverviewGroupOutcome`](#interface-OverviewGroupOutcome) | interface | ×2 | ×2 | `written`: the directories with a structured, current overview after the pass, under rewrite a new one; `missed`: the… | `packages/memory-store/ts/repo_map/populate/overview-pass.ts:43-48` |
| [`OverviewGroup`](#interface-OverviewGroup) | interface | ×1 | ×2 | One scout's directories, all of one depth, sorted by path; `index` is 1-based over the whole pass in run order. | `packages/memory-store/ts/repo_map/populate/overview-pass.ts:35-40` |
| [`predictOverviewGroups`](#interface-predictOverviewGroups) | function | ×1 | ×1 | The groups a run would start, estimated from the map as it is now; deepest depth first. | `packages/memory-store/ts/repo_map/populate/overview-pass.ts:107-123` |
| [`writeOverviews`](#interface-writeOverviews) | function | ×1 | ×1 | Outcomes in run order. | `packages/memory-store/ts/repo_map/populate/overview-pass.ts:83-104` |
| [`OverviewPassOptions`](#interface-OverviewPassOptions) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/overview-pass.ts:24-32` |
| [`needsOverview`](#interface-needsOverview) | function | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/populate/overview-pass.ts:50-56` |
| [`predictedOverviewCandidates`](#interface-predictedOverviewCandidates) | function | ×0 | ×0 | The sorted directories a run is expected to ask for, with `isRewrite` all of them. | `packages/memory-store/ts/repo_map/populate/overview-pass.ts:68-80` |

<a id="interface-OverviewGroupOutcome"></a>

**`OverviewGroupOutcome`** · `packages/memory-store/ts/repo_map/populate/overview-pass.ts:43-48` · interface · ×2 files · ×2 uses

```ts
export interface OverviewGroupOutcome
```

`written`: the directories with a structured, current overview after the pass, under rewrite a new one; `missed`: the others.

<a id="interface-OverviewGroup"></a>

**`OverviewGroup`** · `packages/memory-store/ts/repo_map/populate/overview-pass.ts:35-40` · interface · ×1 files · ×2 uses

```ts
export interface OverviewGroup
```

One scout's directories, all of one depth, sorted by path; `index` is 1-based over the whole pass in run order.

<a id="interface-predictOverviewGroups"></a>

**`predictOverviewGroups`** · `packages/memory-store/ts/repo_map/populate/overview-pass.ts:107-123` · function · ×1 files · ×1 uses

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

**`writeOverviews`** · `packages/memory-store/ts/repo_map/populate/overview-pass.ts:83-104` · function · ×1 files · ×1 uses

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

**`needsOverview`** · `packages/memory-store/ts/repo_map/populate/overview-pass.ts:50-56` · function · ×0 files · ×0 uses

```ts
export function needsOverview(directory: DirectoryView): boolean
```

<a id="interface-predictedOverviewCandidates"></a>

**`predictedOverviewCandidates`** · `packages/memory-store/ts/repo_map/populate/overview-pass.ts:68-80` · function · ×0 files · ×0 uses

```ts
export function predictedOverviewCandidates(directories: readonly DirectoryView[], isRewrite: boolean): string[]
```

The sorted directories a run is expected to ask for, with `isRewrite` all of them.
