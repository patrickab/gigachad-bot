# `packages/memory-store/ts/repo_map/explore/decoupling-pass.ts`

The decoupling pass: scouts examine folders for mixed or spread concerns and for boundaries that are missing or…

## Directory

- [`packages/memory-store/ts/repo_map/explore/`](../explore.md)

## Imports

- [`packages/memory-store/ts/repo_map/explore/coupling.ts`](coupling.ts.md)
- [`packages/memory-store/ts/repo_map/explore/findings.ts`](findings.ts.md)
- [`packages/memory-store/ts/repo_map/explore/recorded-jobs.ts`](recorded-jobs.ts.md)
- [`packages/memory-store/ts/repo_map/explore/records.ts`](records.ts.md)
- [`packages/memory-store/ts/repo_map/explore/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](../notes/snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/populate/measure.ts`](../populate/measure.ts.md)
- [`packages/memory-store/ts/repo_map/populate/pack.ts`](../populate/pack.ts.md)
- [`packages/memory-store/ts/repo_map/populate/report-block.ts`](../populate/report-block.ts.md)
- [`packages/memory-store/ts/repo_map/populate/scout-rounds.ts`](../populate/scout-rounds.ts.md)
- [`packages/memory-store/ts/repo_map/populate/split.ts`](../populate/split.ts.md)
- [`packages/memory-store/ts/repo_map/populate/types.ts`](../populate/types.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](../store.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/populate/populate.ts`](../populate/populate.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`exploreDecoupling`](#interface-exploreDecoupling) | function | ×1 | ×1 | Examine every coupled folder in the scope that this exploration has not examined yet. | `packages/memory-store/ts/repo_map/explore/decoupling-pass.ts:43-71` |
| [`planDecoupling`](#interface-planDecoupling) | function | ×1 | ×1 | What the pass would do now; scouts an aborted run left open are not waited for, their folders count as left. | `packages/memory-store/ts/repo_map/explore/decoupling-pass.ts:74-83` |

<a id="interface-exploreDecoupling"></a>

**`exploreDecoupling`** · `packages/memory-store/ts/repo_map/explore/decoupling-pass.ts:43-71` · function · ×1 files · ×1 uses

```ts
export async function exploreDecoupling(options: ExplorePassOptions): Promise<DecouplingOutcome>
```

Examine every coupled folder in the scope that this exploration has not examined yet.

<a id="interface-planDecoupling"></a>

**`planDecoupling`** · `packages/memory-store/ts/repo_map/explore/decoupling-pass.ts:74-83` · function · ×1 files · ×1 uses

```ts
export async function planDecoupling({ repositoryDir, scope, exploration }: PlanOptions): Promise<DecouplingPlan>
```

What the pass would do now; scouts an aborted run left open are not waited for, their folders count as left.
