# `packages/memory-store/ts/repo_map/populate/types.ts`

The data shapes only the steps of a populate run share: the outcome of a notes group and the names of the passes.

Consumes:
- The group and scout run shapes of the scouting directory, as types
- The names of the exploring passes, which the explore directory declares

Provides:
- The pass names the command line accepts with `--only`

Invariants:
- Types only, no behaviour

Facts:
- The comment on a group's outcome defines written by file state alone; the check also requires that a note exists and, in a rewrite, that its version is new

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
| [`GroupOutcome`](#interface-GroupOutcome) | interface | ×3 | ×3 | written: the group's files no longer unexplored or stale; missed: those that still are; scoutRuns: first run, then the… | `packages/memory-store/ts/repo_map/populate/types.ts:11-16` |
| [`PassName`](#interface-PassName) | type | ×3 | ×10 | One pass of a run: writing the notes of files or the overviews of directories, checking both against the source, or an… | `packages/memory-store/ts/repo_map/populate/types.ts:19` |

<a id="interface-GroupOutcome"></a>

**`GroupOutcome`** · `packages/memory-store/ts/repo_map/populate/types.ts:11-16` · interface · ×3 files · ×3 uses

```ts
export interface GroupOutcome
```

written: the group's files no longer unexplored or stale; missed: those that still are; scoutRuns: first run, then the retry if one was made.

<a id="interface-PassName"></a>

**`PassName`** · `packages/memory-store/ts/repo_map/populate/types.ts:19` · type · ×3 files · ×10 uses

```ts
export type PassName
```

One pass of a run: writing the notes of files or the overviews of directories, checking both against the source, or an exploring pass.
