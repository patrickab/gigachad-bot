# `packages/memory-store/ts/repo_map/populate/types.ts`

The data shapes the steps of a populate run hand to each other: sizes, groups, packs and scout outcomes.

Provides:
- The shared vocabulary of measuring, splitting, packing, running scouts and reporting

Invariants:
- Types only, no behaviour
- A scout run without a failure means that the factory answered it in state done, not that its notes were written
- Only a scout run without a failure carries a report
- A run marked as maybe still running always has a failure; a failure alone does not mean that the scout ended

Facts:
- The comment on a group's outcome defines written by file state alone; the check also requires that a note exists and, in a rewrite, that its version is new

## Directory

- [`packages/memory-store/ts/repo_map/populate/`](../populate.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/check-pass.ts`](../checks/check-pass.ts.md)
- [`packages/memory-store/ts/repo_map/checks/types.ts`](../checks/types.ts.md)
- [`packages/memory-store/ts/repo_map/cli/populate.ts`](../cli/populate.ts.md)
- [`packages/memory-store/ts/repo_map/explore/decoupling-pass.ts`](../explore/decoupling-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/judge-pass.ts`](../explore/judge-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/recorded-jobs.ts`](../explore/recorded-jobs.ts.md)
- [`packages/memory-store/ts/repo_map/explore/types.ts`](../explore/types.ts.md)
- [`packages/memory-store/ts/repo_map/explore/workflow-pass.ts`](../explore/workflow-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/fan-out.ts`](fan-out.ts.md)
- [`packages/memory-store/ts/repo_map/populate/measure.ts`](measure.ts.md)
- [`packages/memory-store/ts/repo_map/populate/overview-pass.ts`](overview-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/pack.ts`](pack.ts.md)
- [`packages/memory-store/ts/repo_map/populate/populate.ts`](populate.ts.md)
- [`packages/memory-store/ts/repo_map/populate/report.ts`](report.ts.md)
- [`packages/memory-store/ts/repo_map/populate/scout-rounds.ts`](scout-rounds.ts.md)
- [`packages/memory-store/ts/repo_map/populate/split.ts`](split.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ScoutRun`](#interface-ScoutRun) | interface | ×10 | ×30 | One started scout. failure: null when the factory answered a scout in state done, else the reason as text. costDollars:… | `packages/memory-store/ts/repo_map/populate/types.ts:37-43` |
| [`SizedFile`](#interface-SizedFile) | interface | ×5 | ×15 | A file of the map with its Repomix token count; path repository-relative POSIX. | `packages/memory-store/ts/repo_map/populate/types.ts:9-12` |
| [`Group`](#interface-Group) | interface | ×4 | ×8 | index 1-based in run order; parts: the labels of its parts in tree order; files in tree order; tokens: their sum. | `packages/memory-store/ts/repo_map/populate/types.ts:22-27` |
| [`GroupOutcome`](#interface-GroupOutcome) | interface | ×3 | ×3 | written: the group's files no longer unexplored or stale; missed: those that still are; scoutRuns: first run, then the… | `packages/memory-store/ts/repo_map/populate/types.ts:46-51` |
| [`PassName`](#interface-PassName) | type | ×3 | ×10 | One pass of a run: writing the notes of files or the overviews of directories, checking both against the source, or a… | `packages/memory-store/ts/repo_map/populate/types.ts:54` |
| [`GroupPack`](#interface-GroupPack) | interface | ×2 | ×2 | directory: absolute, outside the repository; partPaths: absolute, in reading order; entryCandidates: the packed files… | `packages/memory-store/ts/repo_map/populate/types.ts:30-34` |
| [`Measurement`](#interface-Measurement) | interface | ×1 | ×1 | files sorted by path (code unit); skipped: candidates Repomix left out, sorted; tooLarge: files no scout can read… | `packages/memory-store/ts/repo_map/populate/types.ts:15-19` |

<a id="interface-ScoutRun"></a>

**`ScoutRun`** · `packages/memory-store/ts/repo_map/populate/types.ts:37-43` · interface · ×10 files · ×30 uses

```ts
export interface ScoutRun
```

One started scout. failure: null when the factory answered a scout in state done, else the reason as text. costDollars: scout.usage.cost of the answer, null when absent. report: the whole report of a scout in state done, else null. mayStillRun: the engine stopped waiting without having seen a final state.

<a id="interface-SizedFile"></a>

**`SizedFile`** · `packages/memory-store/ts/repo_map/populate/types.ts:9-12` · interface · ×5 files · ×15 uses

```ts
export interface SizedFile
```

A file of the map with its Repomix token count; path repository-relative POSIX.

<a id="interface-Group"></a>

**`Group`** · `packages/memory-store/ts/repo_map/populate/types.ts:22-27` · interface · ×4 files · ×8 uses

```ts
export interface Group
```

index 1-based in run order; parts: the labels of its parts in tree order; files in tree order; tokens: their sum.

<a id="interface-GroupOutcome"></a>

**`GroupOutcome`** · `packages/memory-store/ts/repo_map/populate/types.ts:46-51` · interface · ×3 files · ×3 uses

```ts
export interface GroupOutcome
```

written: the group's files no longer unexplored or stale; missed: those that still are; scoutRuns: first run, then the retry if one was made.

<a id="interface-PassName"></a>

**`PassName`** · `packages/memory-store/ts/repo_map/populate/types.ts:54` · type · ×3 files · ×10 uses

```ts
export type PassName
```

One pass of a run: writing the notes of files or the overviews of directories, checking both against the source, or a search for findings about the code (workflows, decoupling) and its judges.

<a id="interface-GroupPack"></a>

**`GroupPack`** · `packages/memory-store/ts/repo_map/populate/types.ts:30-34` · interface · ×2 files · ×2 uses

```ts
export interface GroupPack
```

directory: absolute, outside the repository; partPaths: absolute, in reading order; entryCandidates: the packed files no file of the map imports, in the given order.

<a id="interface-Measurement"></a>

**`Measurement`** · `packages/memory-store/ts/repo_map/populate/types.ts:15-19` · interface · ×1 files · ×1 uses

```ts
export interface Measurement
```

files sorted by path (code unit); skipped: candidates Repomix left out, sorted; tooLarge: files no scout can read whole, sorted.
