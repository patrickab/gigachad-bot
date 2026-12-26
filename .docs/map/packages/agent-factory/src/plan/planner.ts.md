# `packages/agent-factory/src/plan/planner.ts`

The optional planner of a repository (contract planner-run): a read-only child (`runRoleChild`, role `planner`) that…

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](../agents/context-launcher.ts.md)
- [`packages/agent-factory/src/agents/context-map.ts`](../agents/context-map.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/agents/thread-launch.ts`](../agents/thread-launch.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/agent-values.ts`](../base/agent-values.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](../base/engine.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/job.ts`](../base/job.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](brainstorm.ts.md)
- [`packages/agent-factory/src/plan/graph.ts`](graph.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](plan-store.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-planner.ts`](../actions/actions-planner.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/plan/planner-runner.ts`](planner-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlannerRun`](#interface-PlannerRun) | type | ×2 | ×5 |  | `packages/agent-factory/src/plan/planner.ts:61-76` |
| [`readPlannerRun`](#interface-readPlannerRun) | function | ×2 | ×2 | The latest planner run of the repository; null before its first. | `packages/agent-factory/src/plan/planner.ts:147-149` |
| [`PlannerEnd`](#interface-PlannerEnd) | type | ×1 | ×1 |  | `packages/agent-factory/src/plan/planner.ts:78` |
| [`plannerJob`](#interface-plannerJob) | constant | ×1 | ×1 | The planner of a repository as a detached job; its id is the primary checkout. | `packages/agent-factory/src/plan/planner.ts:111-122` |
| [`plannerRunsOf`](#interface-plannerRunsOf) | function | ×1 | ×1 | Every run `origin` started, in any repository; a repository whose records do not read is skipped. | `packages/agent-factory/src/plan/planner.ts:152-158` |
| [`plannersDir`](#interface-plannersDir) | constant | ×1 | ×1 |  | `packages/agent-factory/src/plan/planner.ts:86` |
| [`recordPlannerEnd`](#interface-recordPlannerEnd) | function | ×1 | ×1 |  | `packages/agent-factory/src/plan/planner.ts:223-225` |
| [`runPlannerAgent`](#interface-runPlannerAgent) | function | ×1 | ×1 | Runs the agent of `run` in a reading folder at the tip of the target branch; throws when it does not end done. | `packages/agent-factory/src/plan/planner.ts:269-305` |
| [`startPlanner`](#interface-startPlanner) | function | ×1 | ×1 | Starts a planner run in the background; `busy` while one runs in the repository. | `packages/agent-factory/src/plan/planner.ts:203-221` |
| [`PlannerBriefing`](#interface-PlannerBriefing) | type | ×0 | ×0 | The parts of the brief that the runner reads; `messages` is empty when none waits. | `packages/agent-factory/src/plan/planner.ts:228` |
| [`PlannerDone`](#interface-PlannerDone) | type | ×0 | ×0 | What the agent ends its run with. | `packages/agent-factory/src/plan/planner.ts:57` |
| [`PlannerRequest`](#interface-PlannerRequest) | type | ×0 | ×0 | `plans`: names or record ids; undefined: all open plans. | `packages/agent-factory/src/plan/planner.ts:200` |
| [`appendPlannerEvent`](#interface-appendPlannerEvent) | function | ×0 | ×0 |  | `packages/agent-factory/src/plan/planner.ts:92-96` |

<a id="interface-PlannerRun"></a>

**`PlannerRun`** · `packages/agent-factory/src/plan/planner.ts:61-76` · type · ×2 files · ×5 uses

```ts
export type PlannerRun
```

<a id="interface-readPlannerRun"></a>

**`readPlannerRun`** · `packages/agent-factory/src/plan/planner.ts:147-149` · function · ×2 files · ×2 uses

```ts
export async function readPlannerRun(repo: string): Promise<PlannerRun | null>
```

The latest planner run of the repository; null before its first.

<a id="interface-PlannerEnd"></a>

**`PlannerEnd`** · `packages/agent-factory/src/plan/planner.ts:78` · type · ×1 files · ×1 uses

```ts
export type PlannerEnd
```

<a id="interface-plannerJob"></a>

**`plannerJob`** · `packages/agent-factory/src/plan/planner.ts:111-122` · constant · ×1 files · ×1 uses

```ts
export const plannerJob: JobKind<StoredPlannerEvent[]>
```

The planner of a repository as a detached job; its id is the primary checkout.

<a id="interface-plannerRunsOf"></a>

**`plannerRunsOf`** · `packages/agent-factory/src/plan/planner.ts:152-158` · function · ×1 files · ×1 uses

```ts
export async function plannerRunsOf(origin: string): Promise<PlannerRun[]>
```

Every run `origin` started, in any repository; a repository whose records do not read is skipped.

<a id="interface-plannersDir"></a>

**`plannersDir`** · `packages/agent-factory/src/plan/planner.ts:86` · constant · ×1 files · ×1 uses

```ts
export const plannersDir
```

<a id="interface-recordPlannerEnd"></a>

**`recordPlannerEnd`** · `packages/agent-factory/src/plan/planner.ts:223-225` · function · ×1 files · ×1 uses

```ts
export function recordPlannerEnd(repo: string, id: string, end: PlannerEnd): Promise<void>
```

<a id="interface-runPlannerAgent"></a>

**`runPlannerAgent`** · `packages/agent-factory/src/plan/planner.ts:269-305` · function · ×1 files · ×1 uses

```ts
export async function runPlannerAgent(run: PlannerRun, briefing: PlannerBriefing, log: (text: string) => void): Promise<PlannerDone>
```

Runs the agent of `run` in a reading folder at the tip of the target branch; throws when it does not end done.

<a id="interface-startPlanner"></a>

**`startPlanner`** · `packages/agent-factory/src/plan/planner.ts:203-221` · function · ×1 files · ×1 uses

```ts
export async function startPlanner({ repo, plans: named, request, origin }: PlannerRequest, env: RunnerEnv = process.env): Promise<PlannerRun>
```

Starts a planner run in the background; `busy` while one runs in the repository.

<a id="interface-PlannerBriefing"></a>

**`PlannerBriefing`** · `packages/agent-factory/src/plan/planner.ts:228` · type · ×0 files · ×0 uses

```ts
export type PlannerBriefing
```

The parts of the brief that the runner reads; `messages` is empty when none waits.

<a id="interface-PlannerDone"></a>

**`PlannerDone`** · `packages/agent-factory/src/plan/planner.ts:57` · type · ×0 files · ×0 uses

```ts
export type PlannerDone
```

What the agent ends its run with.

<a id="interface-PlannerRequest"></a>

**`PlannerRequest`** · `packages/agent-factory/src/plan/planner.ts:200` · type · ×0 files · ×0 uses

```ts
export type PlannerRequest
```

`plans`: names or record ids; undefined: all open plans.

<a id="interface-appendPlannerEvent"></a>

**`appendPlannerEvent`** · `packages/agent-factory/src/plan/planner.ts:92-96` · function · ×0 files · ×0 uses

```ts
export async function appendPlannerEvent(repo: string, event: PlannerEvent): Promise<void>
```
