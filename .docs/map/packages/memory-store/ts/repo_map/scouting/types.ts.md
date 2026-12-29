# `packages/memory-store/ts/repo_map/scouting/types.ts`

Types shared by repo-map's scout passes: measured files, their groups and packs, and the record of a scout run.

Provides:
- The shapes passed between measuring, splitting, packing, running scouts and reporting

Facts:
- `ScoutRun.mayStillRun` marks a scout with no seen final state, which may still be running
- A scout run's `report` is set only when it ended done; `failure` is null in that case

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
| [`ScoutRun`](#interface-ScoutRun) | interface | ×12 | ×31 |  | `packages/memory-store/ts/repo_map/scouting/types.ts:37-49` |
| [`Group`](#interface-Group) | interface | ×5 | ×9 |  | `packages/memory-store/ts/repo_map/scouting/types.ts:19-28` |
| [`SizedFile`](#interface-SizedFile) | interface | ×5 | ×14 |  | `packages/memory-store/ts/repo_map/scouting/types.ts:3-8` |
| [`GroupPack`](#interface-GroupPack) | interface | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/scouting/types.ts:30-35` |
| [`Measurement`](#interface-Measurement) | interface | ×1 | ×1 | Every list is sorted by path (code unit). | `packages/memory-store/ts/repo_map/scouting/types.ts:11-17` |

<a id="interface-ScoutRun"></a>

**`ScoutRun`** · `packages/memory-store/ts/repo_map/scouting/types.ts:37-49` · interface · ×12 files · ×31 uses

```ts
export interface ScoutRun
```

<a id="interface-Group"></a>

**`Group`** · `packages/memory-store/ts/repo_map/scouting/types.ts:19-28` · interface · ×5 files · ×9 uses

```ts
export interface Group
```

<a id="interface-SizedFile"></a>

**`SizedFile`** · `packages/memory-store/ts/repo_map/scouting/types.ts:3-8` · interface · ×5 files · ×14 uses

```ts
export interface SizedFile
```

<a id="interface-GroupPack"></a>

**`GroupPack`** · `packages/memory-store/ts/repo_map/scouting/types.ts:30-35` · interface · ×2 files · ×2 uses

```ts
export interface GroupPack
```

<a id="interface-Measurement"></a>

**`Measurement`** · `packages/memory-store/ts/repo_map/scouting/types.ts:11-17` · interface · ×1 files · ×1 uses

```ts
export interface Measurement
```

Every list is sorted by path (code unit).
