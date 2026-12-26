# `packages/memory-store/ts/repo_map/explore/judge-pass.ts`

Has independent agents try to refute each reported problem and settle it as confirmed, rejected or duplicate.

What is confirmed gets planned and built, so a wrong finding costs more than a missing one. `repo-map populate` runs this pass over the findings of an exploration, a recorded search for problems, that still need a judgement: proposed ones, and duplicates whose original was rejected. Each judge gets up to ten findings from neighbouring areas and an index of all, to spot duplicates.

Consumes:
- The findings of the exploration, and its rule for when a judgement is due
- The recorded scout runs, which survive an abort and retry missed findings once

Provides:
- Confirmed, rejected, duplicate and unjudged findings, the last with reasons; a duplicate of a rejected finding counts as unjudged
- A plan of the groups, which is empty when the exploration was not started
- The text of its plan and outcome, and whether an outcome is complete: no finding is left unjudged

Invariants:
- What is left to judge follows from the stored findings, not from the scout log
- Judges run in rounds until nothing in the scope is due; a finding its judge and the retry missed gets no further round, so the run ends
- Judges an aborted run left open are collected before groups are made; a finding whose judge may still run gets no other one in this run
- A judge settles findings of its own group; what it says about others is ignored
- A duplicate of a rejected finding is refused, so that it gets a judgement of its own

State:
- None of its own: verdicts live in the exploration, judges in the scout log

Facts:
- A report's duplicate verdicts are stored after its others: an original that is itself a duplicate judged anew can be named only once its new verdict is stored
- The index shows a duplicate that is judged anew as proposed, so that the rules for proposed findings hold for it
- Two judges can meet the same pair of duplicates at once, so the request has a tie rule: without clearly stronger evidence the smaller number is the original
- A verdict needs a rank whatever its status, and it replaces the finder's
- The outcome also holds findings outside the scope that judges of an aborted run settled; the unjudged ones all lie in the scope

## Directory

- [`packages/memory-store/ts/repo_map/explore/`](../explore.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../../plugin-kit.ts.md)
- [`packages/memory-store/ts/repo_map/explore/findings.ts`](findings.ts.md)
- [`packages/memory-store/ts/repo_map/explore/recorded-jobs.ts`](recorded-jobs.ts.md)
- [`packages/memory-store/ts/repo_map/explore/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/measure.ts`](../scouting/measure.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/pack.ts`](../scouting/pack.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/report-block.ts`](../scouting/report-block.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/scout-rounds.ts`](../scouting/scout-rounds.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/types.ts`](../scouting/types.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](../store.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/populate/populate.ts`](../populate/populate.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`judgeFindings`](#interface-judgeFindings) | function | ×1 | ×1 | Has every due finding in the scope judged; the outcome also holds what judges of an aborted run settled. | `packages/memory-store/ts/repo_map/explore/judge-pass.ts:47-70` |
| [`planJudgement`](#interface-planJudgement) | function | ×1 | ×1 | The groups judges would get now; judges an aborted run left open are not waited for. | `packages/memory-store/ts/repo_map/explore/judge-pass.ts:98-102` |

<a id="interface-judgeFindings"></a>

**`judgeFindings`** · `packages/memory-store/ts/repo_map/explore/judge-pass.ts:47-70` · function · ×1 files · ×1 uses

```ts
export async function judgeFindings(options: ExplorePassOptions): Promise<JudgeOutcome>
```

Has every due finding in the scope judged; the outcome also holds what judges of an aborted run settled.

<a id="interface-planJudgement"></a>

**`planJudgement`** · `packages/memory-store/ts/repo_map/explore/judge-pass.ts:98-102` · function · ×1 files · ×1 uses

```ts
export async function planJudgement(options: Omit<ExplorePassOptions, "factoryCommand" | "workDirectory">): Promise<JudgePlan>
```

The groups judges would get now; judges an aborted run left open are not waited for.
