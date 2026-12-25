# `packages/memory-store/ts/repo_map/explore/types.ts`

Shared data shapes for exploring a repository with agents: recorded jobs, and options, plans and results of each pass.

Consumes:
- The scout engine's request and run and the map's resolved store, as types

Provides:
- The contract between the recorded scout runs and the passes that follow workflows, examine folders and judge findings
- The outcomes and plans that `repo-map populate` reports

Invariants:
- Jobs and workflows are stored as JSON in the map's store: changing their shape changes what earlier records mean
- A pass's accept step must bear a second call with the same report, because an abort can repeat it

Facts:
- `exploration` is the memory_store path of an exploration, not its bare name
- A job's paths are keys, not always file paths: a workflow's name, folders, finding ids or a fixed label for the workflow list
- An empty scope means the whole repository

## Directory

- [`packages/memory-store/ts/repo_map/explore/`](../explore.md)

## Imports

- [`packages/memory-store/ts/repo_map/scouting/scout-rounds.ts`](../scouting/scout-rounds.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/types.ts`](../scouting/types.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](../store.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/explore/decoupling-pass.ts`](decoupling-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/judge-pass.ts`](judge-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/recorded-jobs.ts`](recorded-jobs.ts.md)
- [`packages/memory-store/ts/repo_map/explore/records.ts`](records.ts.md)
- [`packages/memory-store/ts/repo_map/explore/workflow-pass.ts`](workflow-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/populate.ts`](../populate/populate.ts.md)
- [`packages/memory-store/ts/repo_map/populate/report.ts`](../populate/report.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ExplorationJob`](#interface-ExplorationJob) | type | ×4 | ×13 | What one scout works on. | `packages/memory-store/ts/repo_map/explore/types.ts:22-27` |
| [`ExplorePassOptions`](#interface-ExplorePassOptions) | interface | ×4 | ×12 |  | `packages/memory-store/ts/repo_map/explore/types.ts:122-129` |
| [`RecordedPass`](#interface-RecordedPass) | interface | ×4 | ×8 | What a pass supplies to run its scouts as recorded jobs. `paths` are the scout engine's keys: a workflow's name,… | `packages/memory-store/ts/repo_map/explore/types.ts:43-53` |
| [`AcceptedReport`](#interface-AcceptedReport) | interface | ×3 | ×3 |  | `packages/memory-store/ts/repo_map/explore/types.ts:55-59` |
| [`RecordedOutcome`](#interface-RecordedOutcome) | interface | ×3 | ×5 |  | `packages/memory-store/ts/repo_map/explore/types.ts:61-68` |
| [`DecouplingOutcome`](#interface-DecouplingOutcome) | interface | ×2 | ×3 | The lists hold folders. | `packages/memory-store/ts/repo_map/explore/types.ts:93-100` |
| [`DecouplingPlan`](#interface-DecouplingPlan) | interface | ×2 | ×3 |  | `packages/memory-store/ts/repo_map/explore/types.ts:102-106` |
| [`JudgeOutcome`](#interface-JudgeOutcome) | interface | ×2 | ×3 | The lists hold finding ids. | `packages/memory-store/ts/repo_map/explore/types.ts:109-115` |
| [`JudgePlan`](#interface-JudgePlan) | interface | ×2 | ×3 |  | `packages/memory-store/ts/repo_map/explore/types.ts:117-120` |
| [`WorkflowOutcome`](#interface-WorkflowOutcome) | interface | ×2 | ×3 |  | `packages/memory-store/ts/repo_map/explore/types.ts:75-84` |
| [`WorkflowPlan`](#interface-WorkflowPlan) | interface | ×2 | ×3 |  | `packages/memory-store/ts/repo_map/explore/types.ts:86-90` |
| [`LeftOver`](#interface-LeftOver) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/explore/types.ts:70-73` |
| [`SettledScout`](#interface-SettledScout) | interface | ×1 | ×4 |  | `packages/memory-store/ts/repo_map/explore/types.ts:35-40` |
| [`StartedScout`](#interface-StartedScout) | interface | ×1 | ×3 |  | `packages/memory-store/ts/repo_map/explore/types.ts:29-33` |
| [`Workflow`](#interface-Workflow) | interface | ×1 | ×12 |  | `packages/memory-store/ts/repo_map/explore/types.ts:14-19` |

<a id="interface-ExplorationJob"></a>

**`ExplorationJob`** · `packages/memory-store/ts/repo_map/explore/types.ts:22-27` · type · ×4 files · ×13 uses

```ts
export type ExplorationJob
```

What one scout works on.

<a id="interface-ExplorePassOptions"></a>

**`ExplorePassOptions`** · `packages/memory-store/ts/repo_map/explore/types.ts:122-129` · interface · ×4 files · ×12 uses

```ts
export interface ExplorePassOptions
```

<a id="interface-RecordedPass"></a>

**`RecordedPass`** · `packages/memory-store/ts/repo_map/explore/types.ts:43-53` · interface · ×4 files · ×8 uses

```ts
export interface RecordedPass
```

What a pass supplies to run its scouts as recorded jobs. `paths` are the scout engine's keys: a workflow's name, folders, finding ids, or the workflow list's label.

<a id="interface-AcceptedReport"></a>

**`AcceptedReport`** · `packages/memory-store/ts/repo_map/explore/types.ts:55-59` · interface · ×3 files · ×3 uses

```ts
export interface AcceptedReport
```

<a id="interface-RecordedOutcome"></a>

**`RecordedOutcome`** · `packages/memory-store/ts/repo_map/explore/types.ts:61-68` · interface · ×3 files · ×5 uses

```ts
export interface RecordedOutcome
```

<a id="interface-DecouplingOutcome"></a>

**`DecouplingOutcome`** · `packages/memory-store/ts/repo_map/explore/types.ts:93-100` · interface · ×2 files · ×3 uses

```ts
export interface DecouplingOutcome
```

The lists hold folders.

<a id="interface-DecouplingPlan"></a>

**`DecouplingPlan`** · `packages/memory-store/ts/repo_map/explore/types.ts:102-106` · interface · ×2 files · ×3 uses

```ts
export interface DecouplingPlan
```

<a id="interface-JudgeOutcome"></a>

**`JudgeOutcome`** · `packages/memory-store/ts/repo_map/explore/types.ts:109-115` · interface · ×2 files · ×3 uses

```ts
export interface JudgeOutcome
```

The lists hold finding ids.

<a id="interface-JudgePlan"></a>

**`JudgePlan`** · `packages/memory-store/ts/repo_map/explore/types.ts:117-120` · interface · ×2 files · ×3 uses

```ts
export interface JudgePlan
```

<a id="interface-WorkflowOutcome"></a>

**`WorkflowOutcome`** · `packages/memory-store/ts/repo_map/explore/types.ts:75-84` · interface · ×2 files · ×3 uses

```ts
export interface WorkflowOutcome
```

<a id="interface-WorkflowPlan"></a>

**`WorkflowPlan`** · `packages/memory-store/ts/repo_map/explore/types.ts:86-90` · interface · ×2 files · ×3 uses

```ts
export interface WorkflowPlan
```

<a id="interface-LeftOver"></a>

**`LeftOver`** · `packages/memory-store/ts/repo_map/explore/types.ts:70-73` · interface · ×1 files · ×1 uses

```ts
export interface LeftOver
```

<a id="interface-SettledScout"></a>

**`SettledScout`** · `packages/memory-store/ts/repo_map/explore/types.ts:35-40` · interface · ×1 files · ×4 uses

```ts
export interface SettledScout extends StartedScout
```

<a id="interface-StartedScout"></a>

**`StartedScout`** · `packages/memory-store/ts/repo_map/explore/types.ts:29-33` · interface · ×1 files · ×3 uses

```ts
export interface StartedScout
```

<a id="interface-Workflow"></a>

**`Workflow`** · `packages/memory-store/ts/repo_map/explore/types.ts:14-19` · interface · ×1 files · ×12 uses

```ts
export interface Workflow
```
