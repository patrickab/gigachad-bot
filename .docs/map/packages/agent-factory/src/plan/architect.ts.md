# `packages/agent-factory/src/plan/architect.ts`

Runs a plan's architect, the read-only agent that writes the contracts between its specifications, and logs its turns.

Specifications of one plan are built in parallel, so a plan can ask for an architect to fix the interfaces between them first. This file decides whether one is still needed, starts it as a background job, briefs it and records its result, which the approval then attaches to the waves it declares.

Consumes:
- The plan record's `architect: yes` in the brainstorm: the only thing that asks for an architect
- The repository's `architect` role tier for the model; thinking is fixed at medium
- The repository map and the store's existing contracts, both put into the brief
- From its runner, the check of the turn's handoff (`architecture-result.ts`)

Provides:
- Whether a plan store still waits for its architect, which keeps the approval from declaring waves in that store; a wave declared by hand is not held back
- Per specification the contracts it provides and consumes, from the last done turn
- The architect as a detached job, one live runner per store
- How many turns in a row were cut off, and how many may be before the factory stops starting it by itself
- An empty marker `architects/<URI-encoded store>.changed`, rewritten after every logged event: the notifier watches the one architects folder for all stores

Invariants:
- A `turn` event is closed by an `end` event of the same id unless its runner dies first; the job counts as ended when its latest turn has one
- The architect never changes code: a turn that edited its worktree is recorded as failed

State:
- `<factory home>/architects/<URI-encoded store>/`: `log.jsonl` with the turns, `lock`, `runner.log`, and one directory per turn with its brief and session

Facts:
- The limit on cut-off turns is kept by the due plans' sweep and the plan's standing; `startArchitect` itself does not check it, so a start by hand still runs
- The result arrives as the turn's typed handoff
- A handoff the check refuses goes back to the thread; still refused after the bounded rounds, the turn fails with the refusal
- One done turn settles the store for good: specifications added later start no second architect
- The turn works on the detached tip of the plan's central branch, in a reading folder that is released afterwards
- A marker that cannot be written fails nothing: the event is recorded and is told at the notifier's next slow look

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/agents/agent-roles.ts`](../agents/agent-roles.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](../agents/context-launcher.ts.md)
- [`packages/agent-factory/src/agents/context-map.ts`](../agents/context-map.ts.md)
- [`packages/agent-factory/src/agents/map-use.ts`](../agents/map-use.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/home.ts`](../base/home.ts.md)
- [`packages/agent-factory/src/base/job.ts`](../base/job.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/store.ts`](../base/store.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/architecture-result.ts`](architecture-result.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](plan-store.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/agent-tools.ts`](../actions/agent-tools.ts.md)
- [`packages/agent-factory/src/actions/agent-values.ts`](../actions/agent-values.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/pi/task-detail-tui.ts`](../pi/task-detail-tui.ts.md)
- [`packages/agent-factory/src/plan/architect-runner.ts`](architect-runner.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](plan-standing.ts.md)
- [`packages/agent-factory/src/plan/plan-views.ts`](plan-views.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/views/task-detail.ts`](../views/task-detail.ts.md)
- [`packages/agent-factory/src/wave/in-process-agents-test-kit.ts`](../wave/in-process-agents-test-kit.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`architectJob`](#interface-architectJob) | constant | ×4 | ×6 | The architect of a plan store as a detached job: its record is the store's `log.jsonl`. | `packages/agent-factory/src/plan/architect.ts:73-87` |
| [`ARCHITECT_PLAN_ENV`](#interface-ARCHITECT_PLAN_ENV) | constant | ×3 | ×5 |  | `packages/agent-factory/src/plan/architect.ts:42` |
| [`readArchitectLog`](#interface-readArchitectLog) | function | ×3 | ×3 |  | `packages/agent-factory/src/plan/architect.ts:62-65` |
| [`ArchitectEvent`](#interface-ArchitectEvent) | type | ×2 | ×2 |  | `packages/agent-factory/src/plan/architect.ts:48-52` |
| [`architectPending`](#interface-architectPending) | function | ×2 | ×2 | Whether the store's plan record asks for the architect and no turn of it ended done. | `packages/agent-factory/src/plan/architect.ts:107-113` |
| [`cutOffTurns`](#interface-cutOffTurns) | function | ×2 | ×2 | How many of the architect's latest turns in a row died without an end; 0 while its runner lives or once its latest turn… | `packages/agent-factory/src/plan/architect.ts:93-97` |
| [`MAX_CUT_OFF_TURNS`](#interface-MAX_CUT_OFF_TURNS) | constant | ×1 | ×1 | How many turns in a row may be cut off before the factory stops starting the architect again by itself. | `packages/agent-factory/src/plan/architect.ts:90` |
| [`architectContracts`](#interface-architectContracts) | function | ×1 | ×1 | The contracts of each specification from the store's last done architect turn; empty before one. | `packages/agent-factory/src/plan/architect.ts:116-119` |
| [`architectsDir`](#interface-architectsDir) | constant | ×1 | ×1 |  | `packages/agent-factory/src/plan/architect.ts:55` |
| [`runArchitect`](#interface-runArchitect) | function | ×1 | ×1 | Runs one architect turn between its `turn` and `end` events; answers why it failed, null when done. | `packages/agent-factory/src/plan/architect.ts:191-201` |
| [`startArchitect`](#interface-startArchitect) | function | ×1 | ×1 | Starts the store's detached architect runner; false when one lives. | `packages/agent-factory/src/plan/architect.ts:122-130` |
| [`RecordArchitecture`](#interface-RecordArchitecture) | type | ×0 | ×0 | `architect_done`'s check of a thread's handoff against the plan's store; throws why it is refused. | `packages/agent-factory/src/plan/architect.ts:47` |
| [`appendArchitectEvent`](#interface-appendArchitectEvent) | function | ×0 | ×0 |  | `packages/agent-factory/src/plan/architect.ts:99-103` |
| [`architectDir`](#interface-architectDir) | constant | ×0 | ×0 |  | `packages/agent-factory/src/plan/architect.ts:56` |

<a id="interface-architectJob"></a>

**`architectJob`** · `packages/agent-factory/src/plan/architect.ts:73-87` · constant · ×4 files · ×6 uses

```ts
export const architectJob: JobKind<ArchitectEvent[]>
```

The architect of a plan store as a detached job: its record is the store's `log.jsonl`.

<a id="interface-ARCHITECT_PLAN_ENV"></a>

**`ARCHITECT_PLAN_ENV`** · `packages/agent-factory/src/plan/architect.ts:42` · constant · ×3 files · ×5 uses

```ts
export const ARCHITECT_PLAN_ENV
```

<a id="interface-readArchitectLog"></a>

**`readArchitectLog`** · `packages/agent-factory/src/plan/architect.ts:62-65` · function · ×3 files · ×3 uses

```ts
export async function readArchitectLog(store: string): Promise<ArchitectEvent[]>
```

<a id="interface-ArchitectEvent"></a>

**`ArchitectEvent`** · `packages/agent-factory/src/plan/architect.ts:48-52` · type · ×2 files · ×2 uses

```ts
export type ArchitectEvent
```

<a id="interface-architectPending"></a>

**`architectPending`** · `packages/agent-factory/src/plan/architect.ts:107-113` · function · ×2 files · ×2 uses

```ts
export async function architectPending(store: string): Promise<boolean>
```

Whether the store's plan record asks for the architect and no turn of it ended done.

<a id="interface-cutOffTurns"></a>

**`cutOffTurns`** · `packages/agent-factory/src/plan/architect.ts:93-97` · function · ×2 files · ×2 uses

```ts
export function cutOffTurns({ state, record: events }: Job<ArchitectEvent[]>): number
```

How many of the architect's latest turns in a row died without an end; 0 while its runner lives or once its latest turn ended.

<a id="interface-MAX_CUT_OFF_TURNS"></a>

**`MAX_CUT_OFF_TURNS`** · `packages/agent-factory/src/plan/architect.ts:90` · constant · ×1 files · ×1 uses

```ts
export const MAX_CUT_OFF_TURNS
```

How many turns in a row may be cut off before the factory stops starting the architect again by itself.

<a id="interface-architectContracts"></a>

**`architectContracts`** · `packages/agent-factory/src/plan/architect.ts:116-119` · function · ×1 files · ×1 uses

```ts
export async function architectContracts(store: string): Promise<SpecificationContracts[]>
```

The contracts of each specification from the store's last done architect turn; empty before one.

<a id="interface-architectsDir"></a>

**`architectsDir`** · `packages/agent-factory/src/plan/architect.ts:55` · constant · ×1 files · ×1 uses

```ts
export const architectsDir
```

<a id="interface-runArchitect"></a>

**`runArchitect`** · `packages/agent-factory/src/plan/architect.ts:191-201` · function · ×1 files · ×1 uses

```ts
export async function runArchitect(input: ArchitectInput, log: (text: string) => void, recordArchitecture: RecordArchitecture): Promise<string | null>
```

Runs one architect turn between its `turn` and `end` events; answers why it failed, null when done.

<a id="interface-startArchitect"></a>

**`startArchitect`** · `packages/agent-factory/src/plan/architect.ts:122-130` · function · ×1 files · ×1 uses

```ts
export async function startArchitect(store: string, origin: string | null): Promise<boolean>
```

Starts the store's detached architect runner; false when one lives.

<a id="interface-RecordArchitecture"></a>

**`RecordArchitecture`** · `packages/agent-factory/src/plan/architect.ts:47` · type · ×0 files · ×0 uses

```ts
export type RecordArchitecture
```

`architect_done`'s check of a thread's handoff against the plan's store; throws why it is refused.

<a id="interface-appendArchitectEvent"></a>

**`appendArchitectEvent`** · `packages/agent-factory/src/plan/architect.ts:99-103` · function · ×0 files · ×0 uses

```ts
export async function appendArchitectEvent(store: string, event: Distribute<ArchitectEvent>): Promise<void>
```

<a id="interface-architectDir"></a>

**`architectDir`** · `packages/agent-factory/src/plan/architect.ts:56` · constant · ×0 files · ×0 uses

```ts
export const architectDir
```
