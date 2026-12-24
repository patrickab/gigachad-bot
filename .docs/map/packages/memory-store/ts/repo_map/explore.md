# `packages/memory-store/ts/repo_map/explore`

Runs agents that explore a repository for problems and judge what was found, and remembers their jobs across aborts.

An exploration is one named search through a repository whose findings are kept by the exploration plugin of memory-store; this directory keeps which agent worked on what. The rules the agents share have one home in `findings.ts`: the goal, what counts as a finding, its ranks, the form of the findings in a report, and that these agents only read the map and take none of its texts as proof.

Three passes, each a file of its own, send out the agents. The workflow pass has one agent list the workflows that matter most and then a fresh agent follow each of them across all modules. The decoupling pass looks for parts to separate: `coupling.ts` computes facts from the imports and the git history (import cycles, imports between folders or past a folder's public interface, files that change together), and agents examine the folders these facts name, in groups of neighbours. The judge pass gives every proposed finding to an agent that did not find it, which tries to refute it and settles it as confirmed, rejected or duplicate.

All three start their agents through `recorded-jobs.ts`, which uses the scout engine of the populate command and records each agent in a log in the map's store before waiting for it. When an agent ended, the calling pass takes over what its report holds, and then the log entry is closed. An unusable report, or one that leaves out part of its work, gets one more agent that is told the reason. When storing a report's content fails, the run ends and the entry stays open. A later run of the same exploration first collects the agents an earlier run left open; one that may still run stays open and its work gets no other agent in that run. What is left to do follows from the log for workflows and folders, and from the status of the findings for the judges.

## Where to change

- Change what counts as a finding, its ranks, the form of findings in a report, or what agents are told about using the map: `packages/memory-store/ts/repo_map/explore/findings.ts`
- Add a kind of coupling fact, or change how often files must change together to count as coupled: `packages/memory-store/ts/repo_map/explore/coupling.ts`
- Change which workflows are listed, how many, or how an agent follows one: `packages/memory-store/ts/repo_map/explore/workflow-pass.ts`
- Change which folders are examined for decoupling, how many one agent gets, or what it looks for: `packages/memory-store/ts/repo_map/explore/decoupling-pass.ts`
- Change when a finding is confirmed or rejected, or how many one judge gets: `packages/memory-store/ts/repo_map/explore/judge-pass.ts`

## Parent

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Contents

| Name                                                  | Description |
| ----------------------------------------------------- | --- |
| [`coupling.ts`](explore/coupling.ts.md)               | Reads the facts about how the folders of a repository are coupled, from which scouts look for potential to decouple:… |
| [`decoupling-pass.ts`](explore/decoupling-pass.ts.md) | The decoupling pass: scouts examine folders for mixed or spread concerns and for boundaries that are missing or… |
| [`findings.ts`](explore/findings.ts.md)               | What every scout of an exploring run is told about findings, how its findings are read, and where they are kept. |
| [`judge-pass.ts`](explore/judge-pass.ts.md)           | The judge pass: scouts that found nothing themselves try to refute each proposed finding in the current source and… |
| [`recorded-jobs.ts`](explore/recorded-jobs.ts.md)     | Runs exploring scouts whose jobs survive an abort: each is recorded before it is waited for and settled once its report… |
| [`records.ts`](explore/records.ts.md)                 | What the map's store remembers about exploring scouts: the memory-store Log `exploration-scouts.jsonl`, one item per… |
| [`types.ts`](explore/types.ts.md)                     | Shapes shared by the exploration during a map check: recorded scout jobs, and options, plans and outcomes of the… |
| [`workflow-pass.ts`](explore/workflow-pass.ts.md)     | The workflow pass: one scout lists the workflows that matter most, then one fresh scout per workflow follows it through… |

## Imports from

- [`packages/memory-store/ts/`](../../ts.md)
- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
- [`packages/memory-store/ts/repo_map/notes/`](notes.md)
- [`packages/memory-store/ts/repo_map/populate/`](populate.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/`](checks.md)
- [`packages/memory-store/ts/repo_map/populate/`](populate.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DecouplingOutcome`](explore/types.ts.md#interface-DecouplingOutcome) | interface | ×1 | ×2 | The lists hold folders. | `packages/memory-store/ts/repo_map/explore/types.ts:93-100` |
| [`DecouplingPlan`](explore/types.ts.md#interface-DecouplingPlan) | interface | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/explore/types.ts:102-106` |
| [`ExplorePassOptions`](explore/types.ts.md#interface-ExplorePassOptions) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/explore/types.ts:122-129` |
| [`FINDINGS_FORM`](explore/findings.ts.md#interface-FINDINGS_FORM) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/explore/findings.ts:133-147` |
| [`FINDING_RULES`](explore/findings.ts.md#interface-FINDING_RULES) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/explore/findings.ts:50-90` |
| [`JudgeOutcome`](explore/types.ts.md#interface-JudgeOutcome) | interface | ×1 | ×2 | The lists hold finding ids. | `packages/memory-store/ts/repo_map/explore/types.ts:109-115` |
| [`JudgePlan`](explore/types.ts.md#interface-JudgePlan) | interface | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/explore/types.ts:117-120` |
| [`LeftOver`](explore/types.ts.md#interface-LeftOver) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/explore/types.ts:70-73` |
| [`WorkflowOutcome`](explore/types.ts.md#interface-WorkflowOutcome) | interface | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/explore/types.ts:75-84` |
| [`WorkflowPlan`](explore/types.ts.md#interface-WorkflowPlan) | interface | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/explore/types.ts:86-90` |
| [`explorationPath`](explore/findings.ts.md#interface-explorationPath) | function | ×1 | ×1 | The memory_store path of the exploration `name`; throws for a name that is no valid path part. | `packages/memory-store/ts/repo_map/explore/findings.ts:183-187` |
| [`exploreDecoupling`](explore/decoupling-pass.ts.md#interface-exploreDecoupling) | function | ×1 | ×1 | Examine every coupled folder in the scope that this exploration has not examined yet. | `packages/memory-store/ts/repo_map/explore/decoupling-pass.ts:43-71` |
| [`exploreWorkflows`](explore/workflow-pass.ts.md#interface-exploreWorkflows) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/explore/workflow-pass.ts:66-90` |
| [`findingsAt`](explore/findings.ts.md#interface-findingsAt) | function | ×1 | ×1 | The `findings` list of a report's block; throws an Error naming the entry that breaks a rule. | `packages/memory-store/ts/repo_map/explore/findings.ts:150-152` |
| [`judgeFindings`](explore/judge-pass.ts.md#interface-judgeFindings) | function | ×1 | ×1 | Has every proposed finding in the scope judged; the outcome also holds what judges of an aborted run settled. | `packages/memory-store/ts/repo_map/explore/judge-pass.ts:35-61` |
| [`openRunExploration`](explore/findings.ts.md#interface-openRunExploration) | function | ×1 | ×1 | The memory_store path of the run's exploration, which is started when missing and else continued. | `packages/memory-store/ts/repo_map/explore/findings.ts:163-169` |
| [`planDecoupling`](explore/decoupling-pass.ts.md#interface-planDecoupling) | function | ×1 | ×1 | What the pass would do now; scouts an aborted run left open are not waited for, their folders count as left. | `packages/memory-store/ts/repo_map/explore/decoupling-pass.ts:74-83` |
| [`planJudgement`](explore/judge-pass.ts.md#interface-planJudgement) | function | ×1 | ×1 | The groups judges would get now; judges an aborted run left open are not waited for. | `packages/memory-store/ts/repo_map/explore/judge-pass.ts:64-68` |
| [`planWorkflows`](explore/workflow-pass.ts.md#interface-planWorkflows) | function | ×1 | ×1 | What the pass would do by the scout log as it is now; scouts an aborted run left open are not waited for. | `packages/memory-store/ts/repo_map/explore/workflow-pass.ts:93-97` |

**`DecouplingOutcome`** · `packages/memory-store/ts/repo_map/explore/types.ts:93-100` · interface · ×1 files · ×2 uses

```ts
export interface DecouplingOutcome
```

The lists hold folders.

**`DecouplingPlan`** · `packages/memory-store/ts/repo_map/explore/types.ts:102-106` · interface · ×1 files · ×2 uses

```ts
export interface DecouplingPlan
```

**`ExplorePassOptions`** · `packages/memory-store/ts/repo_map/explore/types.ts:122-129` · interface · ×1 files · ×1 uses

```ts
export interface ExplorePassOptions
```

**`FINDINGS_FORM`** · `packages/memory-store/ts/repo_map/explore/findings.ts:133-147` · constant · ×1 files · ×1 uses

```ts
export const FINDINGS_FORM: readonly string[]
```

**`FINDING_RULES`** · `packages/memory-store/ts/repo_map/explore/findings.ts:50-90` · constant · ×1 files · ×1 uses

```ts
export const FINDING_RULES: readonly string[]
```

**`JudgeOutcome`** · `packages/memory-store/ts/repo_map/explore/types.ts:109-115` · interface · ×1 files · ×2 uses

```ts
export interface JudgeOutcome
```

The lists hold finding ids.

**`JudgePlan`** · `packages/memory-store/ts/repo_map/explore/types.ts:117-120` · interface · ×1 files · ×2 uses

```ts
export interface JudgePlan
```

**`LeftOver`** · `packages/memory-store/ts/repo_map/explore/types.ts:70-73` · interface · ×1 files · ×1 uses

```ts
export interface LeftOver
```

**`WorkflowOutcome`** · `packages/memory-store/ts/repo_map/explore/types.ts:75-84` · interface · ×1 files · ×2 uses

```ts
export interface WorkflowOutcome
```

**`WorkflowPlan`** · `packages/memory-store/ts/repo_map/explore/types.ts:86-90` · interface · ×1 files · ×2 uses

```ts
export interface WorkflowPlan
```

**`explorationPath`** · `packages/memory-store/ts/repo_map/explore/findings.ts:183-187` · function · ×1 files · ×1 uses

```ts
export function explorationPath(store: ResolvedStore, name: string): string
```

The memory_store path of the exploration `name`; throws for a name that is no valid path part.

**`exploreDecoupling`** · `packages/memory-store/ts/repo_map/explore/decoupling-pass.ts:43-71` · function · ×1 files · ×1 uses

```ts
export async function exploreDecoupling(options: ExplorePassOptions): Promise<DecouplingOutcome>
```

Examine every coupled folder in the scope that this exploration has not examined yet.

**`exploreWorkflows`** · `packages/memory-store/ts/repo_map/explore/workflow-pass.ts:66-90` · function · ×1 files · ×1 uses

```ts
export async function exploreWorkflows(options: ExplorePassOptions): Promise<WorkflowOutcome>
```

**`findingsAt`** · `packages/memory-store/ts/repo_map/explore/findings.ts:150-152` · function · ×1 files · ×1 uses

```ts
export function findingsAt(value: unknown, place: string): FindingProposal[]
```

The `findings` list of a report's block; throws an Error naming the entry that breaks a rule.

**`judgeFindings`** · `packages/memory-store/ts/repo_map/explore/judge-pass.ts:35-61` · function · ×1 files · ×1 uses

```ts
export async function judgeFindings(options: ExplorePassOptions): Promise<JudgeOutcome>
```

Has every proposed finding in the scope judged; the outcome also holds what judges of an aborted run settled.

**`openRunExploration`** · `packages/memory-store/ts/repo_map/explore/findings.ts:163-169` · function · ×1 files · ×1 uses

```ts
export async function openRunExploration(store: ResolvedStore, name: string): Promise<string>
```

The memory_store path of the run's exploration, which is started when missing and else continued.

**`planDecoupling`** · `packages/memory-store/ts/repo_map/explore/decoupling-pass.ts:74-83` · function · ×1 files · ×1 uses

```ts
export async function planDecoupling({ repositoryDir, scope, exploration }: PlanOptions): Promise<DecouplingPlan>
```

What the pass would do now; scouts an aborted run left open are not waited for, their folders count as left.

**`planJudgement`** · `packages/memory-store/ts/repo_map/explore/judge-pass.ts:64-68` · function · ×1 files · ×1 uses

```ts
export async function planJudgement(options: Omit<ExplorePassOptions, "factoryCommand" | "workDirectory">): Promise<JudgePlan>
```

The groups judges would get now; judges an aborted run left open are not waited for.

**`planWorkflows`** · `packages/memory-store/ts/repo_map/explore/workflow-pass.ts:93-97` · function · ×1 files · ×1 uses

```ts
export async function planWorkflows(options: Omit<ExplorePassOptions, "factoryCommand" | "workDirectory">): Promise<WorkflowPlan>
```

What the pass would do by the scout log as it is now; scouts an aborted run left open are not waited for.
