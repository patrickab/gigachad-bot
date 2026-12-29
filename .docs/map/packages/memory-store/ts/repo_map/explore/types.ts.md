# `packages/memory-store/ts/repo_map/explore/types.ts`

Shared data shapes for exploring a repository with agents: what a pass is, its plan and result, and recorded jobs.

Consumes:
- The shape of an agent's answer, the scout engine's request and run and the map's resolved store, as types

Provides:
- The contract between the recorded scout runs and the passes that follow workflows, examine folders and explain findings
- The interface of an exploring pass, through which `repo-map populate` runs, plans and reports each one without knowing which it is
- The names `--only` accepts for the exploring passes

Invariants:
- Jobs and workflows are stored as JSON in the map's store: changing their shape changes what earlier records mean
- A pass's accept step must bear a second call with the same report and typed answer, because an abort can repeat it
- A pass's accept step answers an unusable answer with a refusal and its reason, and throws only when storing fails

Facts:
- The job kind `judge` is kept so that stored jobs stay readable; no pass collects it
- In the list of passes plans and outcomes are of unknown type, so the compiler does not catch one handed to another pass than the one that made it
- `exploration` is the memory_store path of an exploration, not its bare name
- A job's paths are keys, not always file paths: a workflow's name, folders, finding ids or a fixed label for the workflow list
- An empty scope means the whole repository

## Directory

- [`packages/memory-store/ts/repo_map/explore/`](../explore.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../../plugin-kit.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/scout-rounds.ts`](../scouting/scout-rounds.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/types.ts`](../scouting/types.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](../store.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/explore/decoupling-pass.ts`](decoupling-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/explain-pass.ts`](explain-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/findings.ts`](findings.ts.md)
- [`packages/memory-store/ts/repo_map/explore/index.ts`](index.ts.md)
- [`packages/memory-store/ts/repo_map/explore/recorded-jobs.ts`](recorded-jobs.ts.md)
- [`packages/memory-store/ts/repo_map/explore/records.ts`](records.ts.md)
- [`packages/memory-store/ts/repo_map/explore/workflow-pass.ts`](workflow-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/populate.ts`](../populate/populate.ts.md)
- [`packages/memory-store/ts/repo_map/populate/report.ts`](../populate/report.ts.md)
- [`packages/memory-store/ts/repo_map/populate/types.ts`](../populate/types.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ExploringPass`](#interface-ExploringPass) | interface | ×6 | ×7 | One exploring pass. `planLines` and `outcomeLines` take what its own `plan` and `run` answered. | `packages/memory-store/ts/repo_map/explore/types.ts:149-160` |
| [`RecordedPass`](#interface-RecordedPass) | interface | ×5 | ×9 | What a pass supplies to run its scouts as recorded jobs. A job's `paths` name its work: a workflow, folders, finding… | `packages/memory-store/ts/repo_map/explore/types.ts:44-54` |
| [`ExplorationJob`](#interface-ExplorationJob) | type | ×4 | ×13 | What one scout works on. | `packages/memory-store/ts/repo_map/explore/types.ts:20-28` |
| [`ExplorePassOptions`](#interface-ExplorePassOptions) | interface | ×4 | ×9 |  | `packages/memory-store/ts/repo_map/explore/types.ts:133-140` |
| [`ExplorePlanOptions`](#interface-ExplorePlanOptions) | type | ×4 | ×4 | Planning starts no scout and writes nothing. | `packages/memory-store/ts/repo_map/explore/types.ts:143` |
| [`RecordedOutcome`](#interface-RecordedOutcome) | interface | ×3 | ×5 |  | `packages/memory-store/ts/repo_map/explore/types.ts:70-77` |
| [`ReportVerdict`](#interface-ReportVerdict) | type | ×3 | ×4 |  | `packages/memory-store/ts/repo_map/explore/types.ts:68` |
| [`AcceptedReport`](#interface-AcceptedReport) | interface | ×2 | ×2 |  | `packages/memory-store/ts/repo_map/explore/types.ts:56-61` |
| [`DecouplingOutcome`](#interface-DecouplingOutcome) | interface | ×1 | ×3 | The lists hold folders. | `packages/memory-store/ts/repo_map/explore/types.ts:102-109` |
| [`DecouplingPlan`](#interface-DecouplingPlan) | interface | ×1 | ×3 |  | `packages/memory-store/ts/repo_map/explore/types.ts:111-115` |
| [`ExplainOutcome`](#interface-ExplainOutcome) | interface | ×1 | ×3 | The lists hold finding ids. | `packages/memory-store/ts/repo_map/explore/types.ts:118-126` |
| [`ExplainPlan`](#interface-ExplainPlan) | interface | ×1 | ×3 |  | `packages/memory-store/ts/repo_map/explore/types.ts:128-131` |
| [`ExploringPassName`](#interface-ExploringPassName) | type | ×1 | ×1 | What `--only` calls the exploring passes. | `packages/memory-store/ts/repo_map/explore/types.ts:146` |
| [`SettledScout`](#interface-SettledScout) | interface | ×1 | ×4 |  | `packages/memory-store/ts/repo_map/explore/types.ts:36-41` |
| [`StartedScout`](#interface-StartedScout) | interface | ×1 | ×3 |  | `packages/memory-store/ts/repo_map/explore/types.ts:30-34` |
| [`Workflow`](#interface-Workflow) | interface | ×1 | ×11 | Workflow and ExplorationJob are stored as JSON: earlier records must stay readable. | `packages/memory-store/ts/repo_map/explore/types.ts:11-17` |
| [`WorkflowOutcome`](#interface-WorkflowOutcome) | interface | ×1 | ×3 |  | `packages/memory-store/ts/repo_map/explore/types.ts:84-93` |
| [`WorkflowPlan`](#interface-WorkflowPlan) | interface | ×1 | ×3 |  | `packages/memory-store/ts/repo_map/explore/types.ts:95-99` |
| [`LeftOver`](#interface-LeftOver) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/explore/types.ts:79-82` |
| [`RefusedReport`](#interface-RefusedReport) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/explore/types.ts:63-66` |

<a id="interface-ExploringPass"></a>

**`ExploringPass`** · `packages/memory-store/ts/repo_map/explore/types.ts:149-160` · interface · ×6 files · ×7 uses

```ts
export interface ExploringPass<Plan = unknown, Outcome = unknown>
```

One exploring pass. `planLines` and `outcomeLines` take what its own `plan` and `run` answered.

<a id="interface-RecordedPass"></a>

**`RecordedPass`** · `packages/memory-store/ts/repo_map/explore/types.ts:44-54` · interface · ×5 files · ×9 uses

```ts
export interface RecordedPass
```

What a pass supplies to run its scouts as recorded jobs. A job's `paths` name its work: a workflow, folders, finding ids or the list label.

<a id="interface-ExplorationJob"></a>

**`ExplorationJob`** · `packages/memory-store/ts/repo_map/explore/types.ts:20-28` · type · ×4 files · ×13 uses

```ts
export type ExplorationJob
```

What one scout works on.

<a id="interface-ExplorePassOptions"></a>

**`ExplorePassOptions`** · `packages/memory-store/ts/repo_map/explore/types.ts:133-140` · interface · ×4 files · ×9 uses

```ts
export interface ExplorePassOptions
```

<a id="interface-ExplorePlanOptions"></a>

**`ExplorePlanOptions`** · `packages/memory-store/ts/repo_map/explore/types.ts:143` · type · ×4 files · ×4 uses

```ts
export type ExplorePlanOptions
```

Planning starts no scout and writes nothing.

<a id="interface-RecordedOutcome"></a>

**`RecordedOutcome`** · `packages/memory-store/ts/repo_map/explore/types.ts:70-77` · interface · ×3 files · ×5 uses

```ts
export interface RecordedOutcome
```

<a id="interface-ReportVerdict"></a>

**`ReportVerdict`** · `packages/memory-store/ts/repo_map/explore/types.ts:68` · type · ×3 files · ×4 uses

```ts
export type ReportVerdict
```

<a id="interface-AcceptedReport"></a>

**`AcceptedReport`** · `packages/memory-store/ts/repo_map/explore/types.ts:56-61` · interface · ×2 files · ×2 uses

```ts
export interface AcceptedReport
```

<a id="interface-DecouplingOutcome"></a>

**`DecouplingOutcome`** · `packages/memory-store/ts/repo_map/explore/types.ts:102-109` · interface · ×1 files · ×3 uses

```ts
export interface DecouplingOutcome
```

The lists hold folders.

<a id="interface-DecouplingPlan"></a>

**`DecouplingPlan`** · `packages/memory-store/ts/repo_map/explore/types.ts:111-115` · interface · ×1 files · ×3 uses

```ts
export interface DecouplingPlan
```

<a id="interface-ExplainOutcome"></a>

**`ExplainOutcome`** · `packages/memory-store/ts/repo_map/explore/types.ts:118-126` · interface · ×1 files · ×3 uses

```ts
export interface ExplainOutcome
```

The lists hold finding ids.

<a id="interface-ExplainPlan"></a>

**`ExplainPlan`** · `packages/memory-store/ts/repo_map/explore/types.ts:128-131` · interface · ×1 files · ×3 uses

```ts
export interface ExplainPlan
```

<a id="interface-ExploringPassName"></a>

**`ExploringPassName`** · `packages/memory-store/ts/repo_map/explore/types.ts:146` · type · ×1 files · ×1 uses

```ts
export type ExploringPassName
```

What `--only` calls the exploring passes.

<a id="interface-SettledScout"></a>

**`SettledScout`** · `packages/memory-store/ts/repo_map/explore/types.ts:36-41` · interface · ×1 files · ×4 uses

```ts
export interface SettledScout extends StartedScout
```

<a id="interface-StartedScout"></a>

**`StartedScout`** · `packages/memory-store/ts/repo_map/explore/types.ts:30-34` · interface · ×1 files · ×3 uses

```ts
export interface StartedScout
```

<a id="interface-Workflow"></a>

**`Workflow`** · `packages/memory-store/ts/repo_map/explore/types.ts:11-17` · interface · ×1 files · ×11 uses

```ts
export interface Workflow
```

Workflow and ExplorationJob are stored as JSON: earlier records must stay readable.

<a id="interface-WorkflowOutcome"></a>

**`WorkflowOutcome`** · `packages/memory-store/ts/repo_map/explore/types.ts:84-93` · interface · ×1 files · ×3 uses

```ts
export interface WorkflowOutcome
```

<a id="interface-WorkflowPlan"></a>

**`WorkflowPlan`** · `packages/memory-store/ts/repo_map/explore/types.ts:95-99` · interface · ×1 files · ×3 uses

```ts
export interface WorkflowPlan
```

<a id="interface-LeftOver"></a>

**`LeftOver`** · `packages/memory-store/ts/repo_map/explore/types.ts:79-82` · interface · ×0 files · ×0 uses

```ts
export interface LeftOver
```

<a id="interface-RefusedReport"></a>

**`RefusedReport`** · `packages/memory-store/ts/repo_map/explore/types.ts:63-66` · interface · ×0 files · ×0 uses

```ts
export interface RefusedReport
```
