# `packages/memory-store/ts/repo_map/explore/decoupling-pass.ts`

Has agents examine a repository's folders for mixed concerns and missing boundaries, and records what they find.

`repo-map populate` runs this pass as part of an exploration, a recorded search for problems. It computes how folders are coupled, gives groups of coupled folders to scouts (exploring agents) and stores their findings for a judge to settle later.

Consumes:
- Coupling facts from imports and git history
- The recorded scout runs, which survive an abort and retry missed folders once
- A started exploration that takes the findings
- The rules on findings, among them those on findings already known

Provides:
- Examined, already examined and unexamined folders with reasons, and the number of findings added
- A plan of the folder groups that starts no scout and waits for none

Invariants:
- Whether a folder is examined is read from the scout log alone: a settled decoupling scout without a failure covers it
- A folder whose earlier scout may still run gets no other one in this run
- The scope chooses the folders, not the facts: a fact is told whole, also when its other side lies outside
- The request names its exploration, so that the factory does not join it to the same request of another exploration, whose log would then keep the result

State:
- None of its own: progress lives in the scout log, findings in the exploration

Facts:
- Folders that no coupling fact names are not examined
- A folder is not divided between scouts, so one larger than the 50,000-token target forms a group of its own
- Facts longer than 8,000 characters go into part files that the request names
- Per pair of folders at most five imports are listed, the rest as a count
- The list of known findings is written once, when the first request is worded, and every later scout of the pass is told the same one

## Directory

- [`packages/memory-store/ts/repo_map/explore/`](../explore.md)

## Imports

- [`packages/memory-store/ts/repo_map/explore/coupling.ts`](coupling.ts.md)
- [`packages/memory-store/ts/repo_map/explore/findings.ts`](findings.ts.md)
- [`packages/memory-store/ts/repo_map/explore/recorded-jobs.ts`](recorded-jobs.ts.md)
- [`packages/memory-store/ts/repo_map/explore/records.ts`](records.ts.md)
- [`packages/memory-store/ts/repo_map/explore/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/notes/snapshot.ts`](../notes/snapshot.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/measure.ts`](../scouting/measure.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/pack.ts`](../scouting/pack.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/report-block.ts`](../scouting/report-block.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/scout-rounds.ts`](../scouting/scout-rounds.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/split.ts`](../scouting/split.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/types.ts`](../scouting/types.ts.md)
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
