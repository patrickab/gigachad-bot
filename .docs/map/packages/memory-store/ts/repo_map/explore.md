# `packages/memory-store/ts/repo_map/explore`

Runs agents that explore a repository for problems and judge what was found, and remembers their jobs across aborts.

An exploration is one named search through a repository; its findings are kept by the exploration plugin of memory-store, while this directory keeps which agent worked on what. `repo-map populate` runs its three passes. The workflow pass has one agent list the main workflows and a fresh one follow each across all modules. The decoupling pass gives agents the folders that imports and git history show as coupled. The agents that follow or examine are also pointed to a file of the findings already recorded in the repository's explorations, when there are any, so that they do not record them again.

The judge pass then hands each proposed finding to an agent told to refute it, which settles it as confirmed, rejected or duplicate. All three start their agents through `recorded-jobs.ts`, which logs each one in the map's store and closes the entry only after the pass has taken over the report or the agent ended without a usable one. An unusable or incomplete report gets one retry; a storage fault ends the run and leaves the entry open. In a later run of the same exploration each pass first collects its own open agents, and work whose agent may still run gets no second one. What is left to do follows from the log for workflows and folders, and from the stored findings for the judges.

## Boundaries

- The exploration plugin of memory-store is imported by its package name, because the plugin boundary forbids a relative import

## Where to change

- Change what counts as a finding, its ranks, the form of findings in a report, or what agents are told about known findings and using the map: `packages/memory-store/ts/repo_map/explore/findings.ts`
- Add a kind of coupling fact, or change how often files must change together to count as coupled: `packages/memory-store/ts/repo_map/explore/coupling.ts`
- Change which workflows are listed, how many, or how an agent follows one: `packages/memory-store/ts/repo_map/explore/workflow-pass.ts`
- Change which folders are examined for decoupling, how many one agent gets, or what it looks for: `packages/memory-store/ts/repo_map/explore/decoupling-pass.ts`
- Change when a finding is confirmed or rejected, or how many one judge gets: `packages/memory-store/ts/repo_map/explore/judge-pass.ts`
- Change how agents of an aborted run are collected, or when a failed job is retried: `packages/memory-store/ts/repo_map/explore/recorded-jobs.ts`, `packages/memory-store/ts/repo_map/explore/records.ts`

## Parent

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Contents

| Name                                                  | Description |
| ----------------------------------------------------- | --- |
| [`coupling.ts`](explore/coupling.ts.md)               | Computes how a repository's folders depend on each other, from imports and from files that change together in git. |
| [`decoupling-pass.ts`](explore/decoupling-pass.ts.md) | Has agents examine a repository's folders for mixed concerns and missing boundaries, and records what they find. |
| [`findings.ts`](explore/findings.ts.md)               | The rules agents get for reporting problems in the code, the reader of their findings, and where these are stored. |
| [`judge-pass.ts`](explore/judge-pass.ts.md)           | Has independent agents try to refute each reported problem and settle it as confirmed, rejected or duplicate. |
| [`recorded-jobs.ts`](explore/recorded-jobs.ts.md)     | Runs exploring agents so that their work survives an aborted run: a later run collects what was left open. |
| [`records.ts`](explore/records.ts.md)                 | Remembers which agent explored what in a repository, so later runs skip finished work and collect open work. |
| [`types.ts`](explore/types.ts.md)                     | Shared data shapes for exploring a repository with agents: recorded jobs, and options, plans and results of each pass. |
| [`workflow-pass.ts`](explore/workflow-pass.ts.md)     | Has agents list a repository's main workflows and follow each through all modules, recording problems they find. |

## Imports from

- [`packages/memory-store/ts/`](../../ts.md)
- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
- [`packages/memory-store/ts/repo_map/notes/`](notes.md)
- [`packages/memory-store/ts/repo_map/scouting/`](scouting.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/`](checks.md)
- [`packages/memory-store/ts/repo_map/populate/`](populate.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`DecouplingOutcome`](explore/types.ts.md#interface-DecouplingOutcome) | interface | ×1 | ×2 | The lists hold folders. | `packages/memory-store/ts/repo_map/explore/types.ts:93-100` |
| [`DecouplingPlan`](explore/types.ts.md#interface-DecouplingPlan) | interface | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/explore/types.ts:102-106` |
| [`ExplorePassOptions`](explore/types.ts.md#interface-ExplorePassOptions) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/explore/types.ts:122-129` |
| [`FINDINGS_FORM`](explore/findings.ts.md#interface-FINDINGS_FORM) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/explore/findings.ts:141-155` |
| [`FINDING_RULES`](explore/findings.ts.md#interface-FINDING_RULES) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/explore/findings.ts:58-98` |
| [`JudgeOutcome`](explore/types.ts.md#interface-JudgeOutcome) | interface | ×1 | ×2 | The lists hold finding ids. | `packages/memory-store/ts/repo_map/explore/types.ts:109-115` |
| [`JudgePlan`](explore/types.ts.md#interface-JudgePlan) | interface | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/explore/types.ts:117-120` |
| [`LeftOver`](explore/types.ts.md#interface-LeftOver) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/explore/types.ts:70-73` |
| [`WorkflowOutcome`](explore/types.ts.md#interface-WorkflowOutcome) | interface | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/explore/types.ts:75-84` |
| [`WorkflowPlan`](explore/types.ts.md#interface-WorkflowPlan) | interface | ×1 | ×2 |  | `packages/memory-store/ts/repo_map/explore/types.ts:86-90` |
| [`explorationPath`](explore/findings.ts.md#interface-explorationPath) | function | ×1 | ×1 | The memory_store path of the exploration `name`; throws for a name that is no valid path part. | `packages/memory-store/ts/repo_map/explore/findings.ts:251-255` |
| [`exploreDecoupling`](explore/decoupling-pass.ts.md#interface-exploreDecoupling) | function | ×1 | ×1 | Examine every coupled folder in the scope that this exploration has not examined yet. | `packages/memory-store/ts/repo_map/explore/decoupling-pass.ts:43-71` |
| [`exploreWorkflows`](explore/workflow-pass.ts.md#interface-exploreWorkflows) | function | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/explore/workflow-pass.ts:68-92` |
| [`findingsAt`](explore/findings.ts.md#interface-findingsAt) | function | ×1 | ×1 | The `findings` list of a report's block; throws an Error naming the entry that breaks a rule. | `packages/memory-store/ts/repo_map/explore/findings.ts:158-160` |
| [`judgeFindings`](explore/judge-pass.ts.md#interface-judgeFindings) | function | ×1 | ×1 | Has every due finding in the scope judged; the outcome also holds what judges of an aborted run settled. | `packages/memory-store/ts/repo_map/explore/judge-pass.ts:47-70` |
| [`knownFindingsRules`](explore/findings.ts.md#interface-knownFindingsRules) | function | ×1 | ×1 | What a finder is told about the findings recorded already, which are written into `workDirectory`; no lines when no… | `packages/memory-store/ts/repo_map/explore/findings.ts:174-190` |
| [`openRunExploration`](explore/findings.ts.md#interface-openRunExploration) | function | ×1 | ×1 | The memory_store path of the run's exploration, which is started when missing and else continued. | `packages/memory-store/ts/repo_map/explore/findings.ts:231-237` |
| [`planDecoupling`](explore/decoupling-pass.ts.md#interface-planDecoupling) | function | ×1 | ×1 | What the pass would do now; scouts an aborted run left open are not waited for, their folders count as left. | `packages/memory-store/ts/repo_map/explore/decoupling-pass.ts:74-83` |
| [`planJudgement`](explore/judge-pass.ts.md#interface-planJudgement) | function | ×1 | ×1 | The groups judges would get now; judges an aborted run left open are not waited for. | `packages/memory-store/ts/repo_map/explore/judge-pass.ts:98-102` |
| [`planWorkflows`](explore/workflow-pass.ts.md#interface-planWorkflows) | function | ×1 | ×1 | What the pass would do by the scout log as it is now; scouts an aborted run left open are not waited for. | `packages/memory-store/ts/repo_map/explore/workflow-pass.ts:95-99` |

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

**`FINDINGS_FORM`** · `packages/memory-store/ts/repo_map/explore/findings.ts:141-155` · constant · ×1 files · ×1 uses

```ts
export const FINDINGS_FORM: readonly string[]
```

**`FINDING_RULES`** · `packages/memory-store/ts/repo_map/explore/findings.ts:58-98` · constant · ×1 files · ×1 uses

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

**`explorationPath`** · `packages/memory-store/ts/repo_map/explore/findings.ts:251-255` · function · ×1 files · ×1 uses

```ts
export function explorationPath(store: ResolvedStore, name: string): string
```

The memory_store path of the exploration `name`; throws for a name that is no valid path part.

**`exploreDecoupling`** · `packages/memory-store/ts/repo_map/explore/decoupling-pass.ts:43-71` · function · ×1 files · ×1 uses

```ts
export async function exploreDecoupling(options: ExplorePassOptions): Promise<DecouplingOutcome>
```

Examine every coupled folder in the scope that this exploration has not examined yet.

**`exploreWorkflows`** · `packages/memory-store/ts/repo_map/explore/workflow-pass.ts:68-92` · function · ×1 files · ×1 uses

```ts
export async function exploreWorkflows(options: ExplorePassOptions): Promise<WorkflowOutcome>
```

**`findingsAt`** · `packages/memory-store/ts/repo_map/explore/findings.ts:158-160` · function · ×1 files · ×1 uses

```ts
export function findingsAt(value: unknown, place: string): FindingProposal[]
```

The `findings` list of a report's block; throws an Error naming the entry that breaks a rule.

**`judgeFindings`** · `packages/memory-store/ts/repo_map/explore/judge-pass.ts:47-70` · function · ×1 files · ×1 uses

```ts
export async function judgeFindings(options: ExplorePassOptions): Promise<JudgeOutcome>
```

Has every due finding in the scope judged; the outcome also holds what judges of an aborted run settled.

**`knownFindingsRules`** · `packages/memory-store/ts/repo_map/explore/findings.ts:174-190` · function · ×1 files · ×1 uses

```ts
export async function knownFindingsRules(store: ResolvedStore, workDirectory: string): Promise<string[]>
```

What a finder is told about the findings recorded already, which are written into `workDirectory`;
no lines when no exploration of the repository has a finding.

**`openRunExploration`** · `packages/memory-store/ts/repo_map/explore/findings.ts:231-237` · function · ×1 files · ×1 uses

```ts
export async function openRunExploration(store: ResolvedStore, name: string): Promise<string>
```

The memory_store path of the run's exploration, which is started when missing and else continued.

**`planDecoupling`** · `packages/memory-store/ts/repo_map/explore/decoupling-pass.ts:74-83` · function · ×1 files · ×1 uses

```ts
export async function planDecoupling({ repositoryDir, scope, exploration }: PlanOptions): Promise<DecouplingPlan>
```

What the pass would do now; scouts an aborted run left open are not waited for, their folders count as left.

**`planJudgement`** · `packages/memory-store/ts/repo_map/explore/judge-pass.ts:98-102` · function · ×1 files · ×1 uses

```ts
export async function planJudgement(options: Omit<ExplorePassOptions, "factoryCommand" | "workDirectory">): Promise<JudgePlan>
```

The groups judges would get now; judges an aborted run left open are not waited for.

**`planWorkflows`** · `packages/memory-store/ts/repo_map/explore/workflow-pass.ts:95-99` · function · ×1 files · ×1 uses

```ts
export async function planWorkflows(options: Omit<ExplorePassOptions, "factoryCommand" | "workDirectory">): Promise<WorkflowPlan>
```

What the pass would do by the scout log as it is now; scouts an aborted run left open are not waited for.
