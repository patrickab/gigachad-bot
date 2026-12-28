# `packages/memory-store/ts/repo_map/populate/types.ts`

The data shapes only the steps of a populate run share: the outcome of a notes group and the names of the passes.

Consumes:
- The group and scout run shapes of the scouting directory, as types
- The names of the exploring passes, which the explore directory declares

Provides:
- The pass names the command line accepts with `--only`

Invariants:
- Types only, no behaviour

## Directory

- [`packages/memory-store/ts/repo_map/populate/`](../populate.md)

## Imports

- [`packages/memory-store/ts/repo_map/explore/types.ts`](../explore/types.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/types.ts`](../scouting/types.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/cli/populate.ts`](../cli/populate.ts.md)
- [`packages/memory-store/ts/repo_map/populate/fan-out.ts`](fan-out.ts.md)
- [`packages/memory-store/ts/repo_map/populate/populate.ts`](populate.ts.md)
- [`packages/memory-store/ts/repo_map/populate/report.ts`](report.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`GroupOutcome`](#interface-GroupOutcome) | interface | ×3 | ×3 | What the notes pass did with one group; `scoutRuns`: the first run, then the retry if one was made. | `packages/memory-store/ts/repo_map/populate/types.ts:6-11` |
| [`PassName`](#interface-PassName) | type | ×3 | ×10 |  | `packages/memory-store/ts/repo_map/populate/types.ts:13` |

<a id="interface-GroupOutcome"></a>

**`GroupOutcome`** · `packages/memory-store/ts/repo_map/populate/types.ts:6-11` · interface · ×3 files · ×3 uses

```ts
export interface GroupOutcome
```

What the notes pass did with one group; `scoutRuns`: the first run, then the retry if one was made.

<a id="interface-PassName"></a>

**`PassName`** · `packages/memory-store/ts/repo_map/populate/types.ts:13` · type · ×3 files · ×10 uses

```ts
export type PassName
```
