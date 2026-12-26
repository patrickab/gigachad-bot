# `packages/memory-store/ts/repo_map/explore/types.ts`

Shared data shapes for exploring a repository with agents: what a pass is, its plan and result, and recorded jobs.

Consumes:
- The scout engine's request and run and the map's resolved store, as types

Provides:
- The contract between the recorded scout runs and the passes that follow workflows, examine folders and explain findings
- The interface of an exploring pass, through which `repo-map populate` runs, plans and reports each one without knowing which it is
- The names `--only` accepts for the exploring passes

Invariants:
- Jobs and workflows are stored as JSON in the map's store: changing their shape changes what earlier records mean
- A pass's accept step must bear a second call with the same report, because an abort can repeat it

Facts:
- The job kind `judge` is kept so that stored jobs stay readable; no pass collects it
- In the list of passes plans and outcomes are of unknown type, so the compiler does not catch one handed to another pass than the one that made it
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
- [`packages/memory-store/ts/repo_map/explore/explain-pass.ts`](explain-pass.ts.md)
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
| [`ExploringPass`](#interface-ExploringPass) | interface | ×6 | ×7 | One pass of ./index.ts. A caller that goes over the list hands each plan and outcome back to the pass it came from. | `packages/memory-store/ts/repo_map/explore/types.ts:143-154` |
| [`ExplorationJob`](#interface-ExplorationJob) | type | ×4 | ×13 | What one scout works on. | `packages/memory-store/ts/repo_map/explore/types.ts:22-30` |
| [`ExplorePassOptions`](#interface-ExplorePassOptions) | interface | ×4 | ×9 |  | `packages/memory-store/ts/repo_map/explore/types.ts:127-134` |
| [`ExplorePlanOptions`](#interface-ExplorePlanOptions) | type | ×4 | ×4 | Planning starts no scout and writes nothing. | `packages/memory-store/ts/repo_map/explore/types.ts:137` |
| [`RecordedPass`](#interface-RecordedPass) | interface | ×4 | ×8 | What a pass supplies to run its scouts as recorded jobs. `paths` are the scout engine's keys: a workflow's name,… | `packages/memory-store/ts/repo_map/explore/types.ts:46-56` |
| [`AcceptedReport`](#interface-AcceptedReport) | interface | ×3 | ×3 |  | `packages/memory-store/ts/repo_map/explore/types.ts:58-62` |
| [`RecordedOutcome`](#interface-RecordedOutcome) | interface | ×3 | ×5 |  | `packages/memory-store/ts/repo_map/explore/types.ts:64-71` |
| [`DecouplingOutcome`](#interface-DecouplingOutcome) | interface | ×1 | ×3 | The lists hold folders. | `packages/memory-store/ts/repo_map/explore/types.ts:96-103` |
| [`DecouplingPlan`](#interface-DecouplingPlan) | interface | ×1 | ×3 |  | `packages/memory-store/ts/repo_map/explore/types.ts:105-109` |
| [`ExplainOutcome`](#interface-ExplainOutcome) | interface | ×1 | ×3 | The lists hold finding ids. | `packages/memory-store/ts/repo_map/explore/types.ts:112-120` |
| [`ExplainPlan`](#interface-ExplainPlan) | interface | ×1 | ×3 |  | `packages/memory-store/ts/repo_map/explore/types.ts:122-125` |
| [`ExploringPassName`](#interface-ExploringPassName) | type | ×1 | ×1 | What `--only` calls the exploring passes. | `packages/memory-store/ts/repo_map/explore/types.ts:140` |
| [`SettledScout`](#interface-SettledScout) | interface | ×1 | ×4 |  | `packages/memory-store/ts/repo_map/explore/types.ts:38-43` |
| [`StartedScout`](#interface-StartedScout) | interface | ×1 | ×3 |  | `packages/memory-store/ts/repo_map/explore/types.ts:32-36` |
| [`Workflow`](#interface-Workflow) | interface | ×1 | ×12 |  | `packages/memory-store/ts/repo_map/explore/types.ts:14-19` |
| [`WorkflowOutcome`](#interface-WorkflowOutcome) | interface | ×1 | ×3 |  | `packages/memory-store/ts/repo_map/explore/types.ts:78-87` |
| [`WorkflowPlan`](#interface-WorkflowPlan) | interface | ×1 | ×3 |  | `packages/memory-store/ts/repo_map/explore/types.ts:89-93` |
| [`LeftOver`](#interface-LeftOver) | interface | ×0 | ×0 |  | `packages/memory-store/ts/repo_map/explore/types.ts:73-76` |

<a id="interface-ExploringPass"></a>

**`ExploringPass`** · `packages/memory-store/ts/repo_map/explore/types.ts:143-154` · interface · ×6 files · ×7 uses

```ts
export interface ExploringPass<Plan = unknown, Outcome = unknown>
```

One pass of ./index.ts. A caller that goes over the list hands each plan and outcome back to the pass it came from.

<a id="interface-ExplorationJob"></a>

**`ExplorationJob`** · `packages/memory-store/ts/repo_map/explore/types.ts:22-30` · type · ×4 files · ×13 uses

```ts
export type ExplorationJob
```

What one scout works on.

<a id="interface-ExplorePassOptions"></a>

**`ExplorePassOptions`** · `packages/memory-store/ts/repo_map/explore/types.ts:127-134` · interface · ×4 files · ×9 uses

```ts
export interface ExplorePassOptions
```

<a id="interface-ExplorePlanOptions"></a>

**`ExplorePlanOptions`** · `packages/memory-store/ts/repo_map/explore/types.ts:137` · type · ×4 files · ×4 uses

```ts
export type ExplorePlanOptions
```

Planning starts no scout and writes nothing.

<a id="interface-RecordedPass"></a>

**`RecordedPass`** · `packages/memory-store/ts/repo_map/explore/types.ts:46-56` · interface · ×4 files · ×8 uses

```ts
export interface RecordedPass
```

What a pass supplies to run its scouts as recorded jobs. `paths` are the scout engine's keys: a workflow's name, folders, finding ids, or the workflow list's label.

<a id="interface-AcceptedReport"></a>

**`AcceptedReport`** · `packages/memory-store/ts/repo_map/explore/types.ts:58-62` · interface · ×3 files · ×3 uses

```ts
export interface AcceptedReport
```

<a id="interface-RecordedOutcome"></a>

**`RecordedOutcome`** · `packages/memory-store/ts/repo_map/explore/types.ts:64-71` · interface · ×3 files · ×5 uses

```ts
export interface RecordedOutcome
```

<a id="interface-DecouplingOutcome"></a>

**`DecouplingOutcome`** · `packages/memory-store/ts/repo_map/explore/types.ts:96-103` · interface · ×1 files · ×3 uses

```ts
export interface DecouplingOutcome
```

The lists hold folders.

<a id="interface-DecouplingPlan"></a>

**`DecouplingPlan`** · `packages/memory-store/ts/repo_map/explore/types.ts:105-109` · interface · ×1 files · ×3 uses

```ts
export interface DecouplingPlan
```

<a id="interface-ExplainOutcome"></a>

**`ExplainOutcome`** · `packages/memory-store/ts/repo_map/explore/types.ts:112-120` · interface · ×1 files · ×3 uses

```ts
export interface ExplainOutcome
```

The lists hold finding ids.

<a id="interface-ExplainPlan"></a>

**`ExplainPlan`** · `packages/memory-store/ts/repo_map/explore/types.ts:122-125` · interface · ×1 files · ×3 uses

```ts
export interface ExplainPlan
```

<a id="interface-ExploringPassName"></a>

**`ExploringPassName`** · `packages/memory-store/ts/repo_map/explore/types.ts:140` · type · ×1 files · ×1 uses

```ts
export type ExploringPassName
```

What `--only` calls the exploring passes.

<a id="interface-SettledScout"></a>

**`SettledScout`** · `packages/memory-store/ts/repo_map/explore/types.ts:38-43` · interface · ×1 files · ×4 uses

```ts
export interface SettledScout extends StartedScout
```

<a id="interface-StartedScout"></a>

**`StartedScout`** · `packages/memory-store/ts/repo_map/explore/types.ts:32-36` · interface · ×1 files · ×3 uses

```ts
export interface StartedScout
```

<a id="interface-Workflow"></a>

**`Workflow`** · `packages/memory-store/ts/repo_map/explore/types.ts:14-19` · interface · ×1 files · ×12 uses

```ts
export interface Workflow
```

<a id="interface-WorkflowOutcome"></a>

**`WorkflowOutcome`** · `packages/memory-store/ts/repo_map/explore/types.ts:78-87` · interface · ×1 files · ×3 uses

```ts
export interface WorkflowOutcome
```

<a id="interface-WorkflowPlan"></a>

**`WorkflowPlan`** · `packages/memory-store/ts/repo_map/explore/types.ts:89-93` · interface · ×1 files · ×3 uses

```ts
export interface WorkflowPlan
```

<a id="interface-LeftOver"></a>

**`LeftOver`** · `packages/memory-store/ts/repo_map/explore/types.ts:73-76` · interface · ×0 files · ×0 uses

```ts
export interface LeftOver
```
