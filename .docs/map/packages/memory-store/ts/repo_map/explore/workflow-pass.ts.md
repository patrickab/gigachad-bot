# `packages/memory-store/ts/repo_map/explore/workflow-pass.ts`

Has agents list a repository's main workflows and follow each through all modules, recording problems they find.

Following a workflow from trigger to result shows duplication and slow paths that nobody sees who reads one folder. `repo-map populate` runs this pass as part of an exploration, a recorded search for problems: one agent lists the workflows, then a fresh one follows each.

Consumes:
- The scout log, its only memory of lists and explored workflows
- The recorded scout runs, which survive an abort and retry a refused job once
- The agents' answer contracts `workflow_list` for the list and `code_findings` for a followed workflow
- An exploration the caller has started, which takes the findings
- The rules on findings; those on findings already known go to the scouts that follow a workflow, not to the one that lists them

Provides:
- Explored, already explored and unexplored workflows with reasons, and the number of findings added
- A plan by the log as it is now, in which null workflows mean that an agent lists them first
- The text of its plan and outcome, and whether an outcome is complete: the list came about and no workflow is left unexplored

Invariants:
- A workflow's name is its identity in an exploration: it keys the jobs, the log and the outcome
- Scouts left open by an aborted run are collected first; a workflow or list whose scout may still run gets no other one
- The request names its exploration, so that the factory does not join it to the same request of another exploration, whose log would then keep the result

State:
- The list of known findings, worded once per pass; lists and progress live in the scout log, findings in the exploration

Facts:
- The last usable list of the same scope is kept and reused, also an empty one, so a later run of the exploration makes no new list
- A workflow counts as explored once a scout of it was settled without a failure, whatever scope it was started for; the report lists those explored before in any scope
- A list is refused as a whole when it does not fit its contract (which caps it at 20 entries) or, checked here, has a repeated name, an untracked file or an entry with no file in the scope

## Directory

- [`packages/memory-store/ts/repo_map/explore/`](../explore.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../../plugin-kit.ts.md)
- [`packages/memory-store/ts/repo_map/explore/findings.ts`](findings.ts.md)
- [`packages/memory-store/ts/repo_map/explore/recorded-jobs.ts`](recorded-jobs.ts.md)
- [`packages/memory-store/ts/repo_map/explore/records.ts`](records.ts.md)
- [`packages/memory-store/ts/repo_map/explore/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/git.ts`](../git.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/measure.ts`](../scouting/measure.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/report-lines.ts`](../scouting/report-lines.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/scout-rounds.ts`](../scouting/scout-rounds.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/types.ts`](../scouting/types.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](../store.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/explore/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`workflowPass`](#interface-workflowPass) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/explore/workflow-pass.ts:60-67` |

<a id="interface-workflowPass"></a>

**`workflowPass`** · `packages/memory-store/ts/repo_map/explore/workflow-pass.ts:60-67` · constant · ×1 files · ×1 uses

```ts
export const workflowPass: ExploringPass<WorkflowPlan, WorkflowOutcome>
```
