# `packages/memory-store/ts/repo_map/explore/workflow-pass.ts`

Has agents list a repository's main workflows and follow each through all modules, recording problems they find.

Following a workflow from trigger to result shows duplication and slow paths that nobody sees who reads one folder. `repo-map populate` runs this pass as part of an exploration, a recorded search for problems: one agent lists the workflows, then a fresh one follows each.

Consumes:
- The scout log, its only memory of lists and explored workflows
- The recorded scout runs, which survive an abort and retry a refused job once
- An exploration the caller has started, which takes the findings
- The rules on findings; those on findings already known go to the scouts that follow a workflow, not to the one that lists them

Provides:
- Explored, already explored and unexplored workflows with reasons, and the number of findings added
- A plan by the log as it is now, in which null workflows mean that an agent lists them first

Invariants:
- A workflow's name is its identity in an exploration: it keys the jobs, the log and the outcome
- Scouts left open by an aborted run are collected first; a workflow or list whose scout may still run gets no other one
- The request names its exploration, so that the factory does not join it to the same request of another exploration, whose log would then keep the result

State:
- The list of known findings, worded once per pass; lists and progress live in the scout log, findings in the exploration

Facts:
- The last usable list of the same scope is kept and reused, also an empty one, so a later run of the exploration makes no new list
- A workflow counts as explored once a scout of it was settled without a failure, whatever scope it was started for
- A list is refused as a whole when it has more than 20 entries, a repeated name, an untracked file or an entry with no file in the scope

## Directory

- [`packages/memory-store/ts/repo_map/explore/`](../explore.md)

## Imports

- [`packages/memory-store/ts/repo_map/explore/findings.ts`](findings.ts.md)
- [`packages/memory-store/ts/repo_map/explore/recorded-jobs.ts`](recorded-jobs.ts.md)
- [`packages/memory-store/ts/repo_map/explore/records.ts`](records.ts.md)
- [`packages/memory-store/ts/repo_map/explore/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/git.ts`](../git.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/measure.ts`](../scouting/measure.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/report-block.ts`](../scouting/report-block.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/scout-rounds.ts`](../scouting/scout-rounds.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/types.ts`](../scouting/types.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](../store.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/populate/populate.ts`](../populate/populate.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`exploreWorkflows`](#interface-exploreWorkflows) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/explore/workflow-pass.ts:68-92` |
| [`planWorkflows`](#interface-planWorkflows) | function | ×1 | ×1 | What the pass would do by the scout log as it is now; scouts an aborted run left open are not waited for. | `packages/memory-store/ts/repo_map/explore/workflow-pass.ts:95-99` |

<a id="interface-exploreWorkflows"></a>

**`exploreWorkflows`** · `packages/memory-store/ts/repo_map/explore/workflow-pass.ts:68-92` · function · ×1 files · ×1 uses

```ts
export async function exploreWorkflows(options: ExplorePassOptions): Promise<WorkflowOutcome>
```

<a id="interface-planWorkflows"></a>

**`planWorkflows`** · `packages/memory-store/ts/repo_map/explore/workflow-pass.ts:95-99` · function · ×1 files · ×1 uses

```ts
export async function planWorkflows(options: Omit<ExplorePassOptions, "factoryCommand" | "workDirectory">): Promise<WorkflowPlan>
```

What the pass would do by the scout log as it is now; scouts an aborted run left open are not waited for.
