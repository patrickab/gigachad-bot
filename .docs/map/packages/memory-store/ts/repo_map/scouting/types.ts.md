# `packages/memory-store/ts/repo_map/scouting/types.ts`

Shapes the scouting modules and their callers pass around (types only, no behaviour).

## Directory

- [`packages/memory-store/ts/repo_map/scouting/`](../scouting.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/check-pass.ts`](../checks/check-pass.ts.md)
- [`packages/memory-store/ts/repo_map/checks/types.ts`](../checks/types.ts.md)
- [`packages/memory-store/ts/repo_map/explore/decoupling-pass.ts`](../explore/decoupling-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/explain-pass.ts`](../explore/explain-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/recorded-jobs.ts`](../explore/recorded-jobs.ts.md)
- [`packages/memory-store/ts/repo_map/explore/types.ts`](../explore/types.ts.md)
- [`packages/memory-store/ts/repo_map/explore/workflow-pass.ts`](../explore/workflow-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/fan-out.ts`](../populate/fan-out.ts.md)
- [`packages/memory-store/ts/repo_map/populate/overview-pass.ts`](../populate/overview-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/populate.ts`](../populate/populate.ts.md)
- [`packages/memory-store/ts/repo_map/populate/report.ts`](../populate/report.ts.md)
- [`packages/memory-store/ts/repo_map/populate/types.ts`](../populate/types.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/measure.ts`](measure.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/pack.ts`](pack.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/report-lines.ts`](report-lines.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/scout-rounds.ts`](scout-rounds.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/split.ts`](split.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ScoutRun`](#interface-ScoutRun) | interface | ×12 | ×31 | One started scout. failure: null when the factory answered a scout in state done, else the reason as text. costDollars:… | `packages/memory-store/ts/repo_map/scouting/types.ts:37-43` |
| [`Group`](#interface-Group) | interface | ×5 | ×9 | index 1-based in run order; parts: the labels of its parts in tree order; files in tree order; tokens: their sum. | `packages/memory-store/ts/repo_map/scouting/types.ts:22-27` |
| [`SizedFile`](#interface-SizedFile) | interface | ×5 | ×15 | A file of the map with its Repomix token count; path repository-relative POSIX. | `packages/memory-store/ts/repo_map/scouting/types.ts:9-12` |
| [`GroupPack`](#interface-GroupPack) | interface | ×2 | ×2 | directory: absolute, outside the repository; partPaths: absolute, in reading order; entryCandidates: the packed files… | `packages/memory-store/ts/repo_map/scouting/types.ts:30-34` |
| [`Measurement`](#interface-Measurement) | interface | ×1 | ×1 | files sorted by path (code unit); skipped: candidates Repomix left out, sorted; tooLarge: files no scout can read… | `packages/memory-store/ts/repo_map/scouting/types.ts:15-19` |

<a id="interface-ScoutRun"></a>

**`ScoutRun`** · `packages/memory-store/ts/repo_map/scouting/types.ts:37-43` · interface · ×12 files · ×31 uses

```ts
export interface ScoutRun
```

One started scout. failure: null when the factory answered a scout in state done, else the reason as text. costDollars: scout.usage.cost of the answer, null when absent. report: the whole report of a scout in state done, else null. mayStillRun: the engine stopped waiting without having seen a final state.

<a id="interface-Group"></a>

**`Group`** · `packages/memory-store/ts/repo_map/scouting/types.ts:22-27` · interface · ×5 files · ×9 uses

```ts
export interface Group
```

index 1-based in run order; parts: the labels of its parts in tree order; files in tree order; tokens: their sum.

<a id="interface-SizedFile"></a>

**`SizedFile`** · `packages/memory-store/ts/repo_map/scouting/types.ts:9-12` · interface · ×5 files · ×15 uses

```ts
export interface SizedFile
```

A file of the map with its Repomix token count; path repository-relative POSIX.

<a id="interface-GroupPack"></a>

**`GroupPack`** · `packages/memory-store/ts/repo_map/scouting/types.ts:30-34` · interface · ×2 files · ×2 uses

```ts
export interface GroupPack
```

directory: absolute, outside the repository; partPaths: absolute, in reading order; entryCandidates: the packed files no file of the map imports, in the given order.

<a id="interface-Measurement"></a>

**`Measurement`** · `packages/memory-store/ts/repo_map/scouting/types.ts:15-19` · interface · ×1 files · ×1 uses

```ts
export interface Measurement
```

files sorted by path (code unit); skipped: candidates Repomix left out, sorted; tooLarge: files no scout can read whole, sorted.
