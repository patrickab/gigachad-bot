# `packages/agent-factory/src/plan/planner.ts`

Runs a repository's planner, the read-only agent that reduces the links between open plans, and records its runs.

Consumes:
- The read-only role child, which runs the agent and returns what it handed over
- The `planner_done` hand-over contract of `agent-definitions/contracts`, required of every run
- The open plans' graph and the waiting pool messages from the planner's runner, since modules above plan read them

Provides:
- Start of a background planner run over at least two open plans, one at a time per repository
- A run's summary, proposals and goal conflicts, and the pool messages done runs have read
- A run whose hand-over is missing or refused, that does not end settled or that changes its folder fails
- The receiver's check that goal conflicts name specifications of the repository's brainstorm, used on a text answer here and on the tool's call by `actions/hand-over-tool.ts`

Invariants:
- A run's id is its record's, the agent value `plannerRun` and the one its graph changes carry: `notify/planner-report.ts` finds them by it
- A start first revokes and interrupts the thread a dead runner left, so two planners never change the graph at once

State:
- `planner/<repository URI-encoded>/` in the factory home: the log of runs and their ends, one session folder per run with its brief, the lock and the runner's log
- The empty marker `planner/<repository URI-encoded>.changed`, rewritten on every log append for the notifier's watch

Facts:
- Nothing waits for the planner: no approval, wave or landing reads this module
- The model is that of the repository's `architect` role tier, the thinking level fixed at medium
- A run without an end whose runner died reads `interrupted`
- Asking for a missing hand-over and returning refusals to the agent are the role child's work; this module passes no effect to apply

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](../agents/context-launcher.ts.md)
- [`packages/agent-factory/src/agents/context-map.ts`](../agents/context-map.ts.md)
- [`packages/agent-factory/src/agents/hand-over.ts`](../agents/hand-over.ts.md)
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
- [`packages/agent-factory/src/actions/hand-over-tool.ts`](../actions/hand-over-tool.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/plan/plan-supervisors.ts`](plan-supervisors.ts.md)
- [`packages/agent-factory/src/plan/planner-runner.ts`](planner-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`readPlannerRun`](#interface-readPlannerRun) | function | ×3 | ×3 | The latest planner run of the repository; null before its first. | `packages/agent-factory/src/plan/planner.ts:139-141` |
| [`PlannerRun`](#interface-PlannerRun) | type | ×2 | ×5 |  | `packages/agent-factory/src/plan/planner.ts:52-67` |
| [`PlannerEnd`](#interface-PlannerEnd) | type | ×1 | ×1 | `messageIds`: the pool messages a done run's brief held; missing in an end of an older release. | `packages/agent-factory/src/plan/planner.ts:70` |
| [`checkPlannerDone`](#interface-checkPlannerDone) | constant | ×1 | ×1 | Each id in `goals` is a specification of the repository's brainstorm. | `packages/agent-factory/src/plan/planner.ts:268-276` |
| [`messageIdsOfDoneRuns`](#interface-messageIdsOfDoneRuns) | function | ×1 | ×1 | Ids of the pool messages the done runs of the repository have read. | `packages/agent-factory/src/plan/planner.ts:144-147` |
| [`plannerJob`](#interface-plannerJob) | constant | ×1 | ×1 | The planner of a repository as a detached job; its id is the primary checkout. | `packages/agent-factory/src/plan/planner.ts:103-114` |
| [`plannerRunsOf`](#interface-plannerRunsOf) | function | ×1 | ×1 | Every run `origin` started, in any repository; a repository whose records do not read is skipped. | `packages/agent-factory/src/plan/planner.ts:150-156` |
| [`plannersDir`](#interface-plannersDir) | constant | ×1 | ×1 |  | `packages/agent-factory/src/plan/planner.ts:78` |
| [`recordPlannerEnd`](#interface-recordPlannerEnd) | function | ×1 | ×1 |  | `packages/agent-factory/src/plan/planner.ts:221-223` |
| [`runPlannerAgent`](#interface-runPlannerAgent) | function | ×1 | ×1 | Runs the agent of `run` in a reading folder at the tip of the target branch; throws when it does not end done. | `packages/agent-factory/src/plan/planner.ts:279-315` |
| [`startPlanner`](#interface-startPlanner) | function | ×1 | ×1 | Starts a planner run in the background; `busy` while one runs in the repository. | `packages/agent-factory/src/plan/planner.ts:201-219` |
| [`PlannerBriefing`](#interface-PlannerBriefing) | type | ×0 | ×0 | The parts of the brief that the runner reads; `messages` is empty when none waits. | `packages/agent-factory/src/plan/planner.ts:226` |
| [`PlannerRequest`](#interface-PlannerRequest) | type | ×0 | ×0 | `plans`: names or record ids; undefined: all open plans. | `packages/agent-factory/src/plan/planner.ts:198` |
| [`appendPlannerEvent`](#interface-appendPlannerEvent) | function | ×0 | ×0 |  | `packages/agent-factory/src/plan/planner.ts:84-88` |

<a id="interface-readPlannerRun"></a>

**`readPlannerRun`** · `packages/agent-factory/src/plan/planner.ts:139-141` · function · ×3 files · ×3 uses

```ts
export async function readPlannerRun(repo: string): Promise<PlannerRun | null>
```

The latest planner run of the repository; null before its first.

<a id="interface-PlannerRun"></a>

**`PlannerRun`** · `packages/agent-factory/src/plan/planner.ts:52-67` · type · ×2 files · ×5 uses

```ts
export type PlannerRun
```

<a id="interface-PlannerEnd"></a>

**`PlannerEnd`** · `packages/agent-factory/src/plan/planner.ts:70` · type · ×1 files · ×1 uses

```ts
export type PlannerEnd
```

`messageIds`: the pool messages a done run's brief held; missing in an end of an older release.

<a id="interface-checkPlannerDone"></a>

**`checkPlannerDone`** · `packages/agent-factory/src/plan/planner.ts:268-276` · constant · ×1 files · ×1 uses

```ts
export const checkPlannerDone
```

Each id in `goals` is a specification of the repository's brainstorm.

<a id="interface-messageIdsOfDoneRuns"></a>

**`messageIdsOfDoneRuns`** · `packages/agent-factory/src/plan/planner.ts:144-147` · function · ×1 files · ×1 uses

```ts
export async function messageIdsOfDoneRuns(repo: string): Promise<Set<MessageId>>
```

Ids of the pool messages the done runs of the repository have read.

<a id="interface-plannerJob"></a>

**`plannerJob`** · `packages/agent-factory/src/plan/planner.ts:103-114` · constant · ×1 files · ×1 uses

```ts
export const plannerJob: JobKind<StoredPlannerEvent[]>
```

The planner of a repository as a detached job; its id is the primary checkout.

<a id="interface-plannerRunsOf"></a>

**`plannerRunsOf`** · `packages/agent-factory/src/plan/planner.ts:150-156` · function · ×1 files · ×1 uses

```ts
export async function plannerRunsOf(origin: string): Promise<PlannerRun[]>
```

Every run `origin` started, in any repository; a repository whose records do not read is skipped.

<a id="interface-plannersDir"></a>

**`plannersDir`** · `packages/agent-factory/src/plan/planner.ts:78` · constant · ×1 files · ×1 uses

```ts
export const plannersDir
```

<a id="interface-recordPlannerEnd"></a>

**`recordPlannerEnd`** · `packages/agent-factory/src/plan/planner.ts:221-223` · function · ×1 files · ×1 uses

```ts
export function recordPlannerEnd(repo: string, id: string, end: PlannerEnd): Promise<void>
```

<a id="interface-runPlannerAgent"></a>

**`runPlannerAgent`** · `packages/agent-factory/src/plan/planner.ts:279-315` · function · ×1 files · ×1 uses

```ts
export async function runPlannerAgent(run: PlannerRun, briefing: PlannerBriefing, log: (text: string) => void): Promise<PlannerDone>
```

Runs the agent of `run` in a reading folder at the tip of the target branch; throws when it does not end done.

<a id="interface-startPlanner"></a>

**`startPlanner`** · `packages/agent-factory/src/plan/planner.ts:201-219` · function · ×1 files · ×1 uses

```ts
export async function startPlanner({ repo, plans: named, request, origin }: PlannerRequest, env: RunnerEnv = process.env): Promise<PlannerRun>
```

Starts a planner run in the background; `busy` while one runs in the repository.

<a id="interface-PlannerBriefing"></a>

**`PlannerBriefing`** · `packages/agent-factory/src/plan/planner.ts:226` · type · ×0 files · ×0 uses

```ts
export type PlannerBriefing
```

The parts of the brief that the runner reads; `messages` is empty when none waits.

<a id="interface-PlannerRequest"></a>

**`PlannerRequest`** · `packages/agent-factory/src/plan/planner.ts:198` · type · ×0 files · ×0 uses

```ts
export type PlannerRequest
```

`plans`: names or record ids; undefined: all open plans.

<a id="interface-appendPlannerEvent"></a>

**`appendPlannerEvent`** · `packages/agent-factory/src/plan/planner.ts:84-88` · function · ×0 files · ×0 uses

```ts
export async function appendPlannerEvent(repo: string, event: PlannerEvent): Promise<void>
```
