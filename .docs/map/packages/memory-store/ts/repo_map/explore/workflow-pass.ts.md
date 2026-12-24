# `packages/memory-store/ts/repo_map/explore/workflow-pass.ts`

The workflow pass: one scout lists the workflows that matter most, then one fresh scout per workflow follows it through…

## Directory

- [`packages/memory-store/ts/repo_map/explore/`](../explore.md)

## Imports

- [`packages/memory-store/ts/repo_map/explore/findings.ts`](findings.ts.md)
- [`packages/memory-store/ts/repo_map/explore/recorded-jobs.ts`](recorded-jobs.ts.md)
- [`packages/memory-store/ts/repo_map/explore/records.ts`](records.ts.md)
- [`packages/memory-store/ts/repo_map/explore/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/git.ts`](../git.ts.md)
- [`packages/memory-store/ts/repo_map/populate/measure.ts`](../populate/measure.ts.md)
- [`packages/memory-store/ts/repo_map/populate/report-block.ts`](../populate/report-block.ts.md)
- [`packages/memory-store/ts/repo_map/populate/scout-rounds.ts`](../populate/scout-rounds.ts.md)
- [`packages/memory-store/ts/repo_map/populate/types.ts`](../populate/types.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](../store.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/populate/populate.ts`](../populate/populate.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`exploreWorkflows`](#interface-exploreWorkflows) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/explore/workflow-pass.ts:66-90` |
| [`planWorkflows`](#interface-planWorkflows) | function | ×1 | ×1 | What the pass would do by the scout log as it is now; scouts an aborted run left open are not waited for. | `packages/memory-store/ts/repo_map/explore/workflow-pass.ts:93-97` |

<a id="interface-exploreWorkflows"></a>

**`exploreWorkflows`** · `packages/memory-store/ts/repo_map/explore/workflow-pass.ts:66-90` · function · ×1 files · ×1 uses

```ts
export async function exploreWorkflows(options: ExplorePassOptions): Promise<WorkflowOutcome>
```

<a id="interface-planWorkflows"></a>

**`planWorkflows`** · `packages/memory-store/ts/repo_map/explore/workflow-pass.ts:93-97` · function · ×1 files · ×1 uses

```ts
export async function planWorkflows(options: Omit<ExplorePassOptions, "factoryCommand" | "workDirectory">): Promise<WorkflowPlan>
```

What the pass would do by the scout log as it is now; scouts an aborted run left open are not waited for.
