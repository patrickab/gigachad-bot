# `packages/agent-factory/src/plan/architect.ts`

Runs a plan's architect, the read-only agent that links goals and writes contracts between them, and logs its turns.

Specifications of one plan are built in parallel, so a plan can ask for an architect to fix their interfaces and the links between goals of the open plans first. This file decides whether one is still needed, starts it as a background job, briefs it and records its result, whose contracts and `reads` the approval then attaches to the waves it declares. It also writes the commit message the architect gives for the plan's landing into the plan record.

Consumes:
- The plan record's `architect: yes` in the brainstorm: the only thing that asks for an architect
- The repository's `architect` role tier for the model; thinking is fixed at medium
- The repository map (index and every directory's view), put into the system prompt, and the store's existing contracts, put into the brief
- The plan document, the text of the graph of open plans and the report of other plans' changes, handed in by the caller
- The `architect_done` contract, by which the turn hands over its result; its check runs in the contract's tool
- The plan agents' job records of `base/job.ts`, the role child's reading of a plan agent's hand-over and the agent engine

Provides:
- Whether a plan store still waits for its architect, which keeps the approval from declaring waves in that store
- Per specification the contracts it provides and consumes and what its orchestrator reads, from the last done turn
- A done turn's record of decisions, contracts, proposals and goals that contradict each other
- The plan record's commit title and body, written from the hand-over before the turn ends and replacing what was there
- The architect as a detached job, one live runner per store
- How many turns in a row were cut off, and how many may be before the factory stops starting it by itself
- An empty marker `architects/<URI-encoded store>.changed`, rewritten after every logged event: the notifier watches the one architects folder for all stores

Invariants:
- A `turn` event is closed by an `end` event of the same id unless its runner dies first; the job counts as ended when its latest turn has one
- The architect never changes code: a turn that edited its worktree is recorded as failed
- The run's `architectRun` value is the turn's id: without it `graph.apply` refuses the architect, and it signs each change
- A turn's changes of other plans are reported, or the failure to report logged, before its end is recorded
- A plan never has two architects changing the graph: a new turn first revokes and interrupts the thread a dead runner left, then reports that dead turn
- The agent's session id is the turn's id, by which a later turn finds the left thread

State:
- `<factory home>/architects/<URI-encoded store>/`: `log.jsonl` with the turns, `lock`, `runner.log`, and one directory per turn with its brief and session

Facts:
- A failed write of the commit message into the plan record fails the turn; the architect's log holds no copy of the message
- The map stands in the system prompt, not in `brief.md`, because the read tool would cut it there
- Architects of different plans may run at once; the batches of `graph.apply` keep them apart
- The limit on cut-off turns is kept by the due plans' sweep and the plan's standing; `startArchitect` itself does not check it, so a start by hand still runs
- The hand-over is required: a turn that ends without an accepted `architect_done` call fails, with the last refusal when one was refused; what it writes in its final message is not read
- Links the architect set are stored at once and stay when its turn fails afterwards
- One done turn settles the store for good: specifications added later start no second architect
- The turn works on the detached tip of the plan's central branch, in a reading folder that is released afterwards
- A marker that cannot be written fails nothing: the event is recorded and is told at the notifier's next slow look

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](../agents/context-launcher.ts.md)
- [`packages/agent-factory/src/agents/context-map.ts`](../agents/context-map.ts.md)
- [`packages/agent-factory/src/agents/map-use.ts`](../agents/map-use.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](../agents/role-child.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/agent-values.ts`](../base/agent-values.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/engine.ts`](../base/engine.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/job.ts`](../base/job.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](plan-store.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)

## Imported by

- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/pi/task-detail-tui.ts`](../pi/task-detail-tui.ts.md)
- [`packages/agent-factory/src/plan/architect-runner.ts`](architect-runner.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](plan-standing.ts.md)
- [`packages/agent-factory/src/plan/plan-views.ts`](plan-views.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/views/task-detail.ts`](../views/task-detail.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`architectJob`](#interface-architectJob) | constant | ×5 | ×7 | The architect of a plan store as a detached job: its record is the store's `log.jsonl`. | `packages/agent-factory/src/plan/architect.ts:68-79` |
| [`architectPending`](#interface-architectPending) | function | ×3 | ×3 | Whether the store's plan record asks for the architect and no turn of it ended done. | `packages/agent-factory/src/plan/architect.ts:93-99` |
| [`readArchitectLog`](#interface-readArchitectLog) | unknown | ×3 | ×3 |  | `packages/agent-factory/src/plan/architect.ts` |
| [`ArchitectEvent`](#interface-ArchitectEvent) | type | ×2 | ×2 |  | `packages/agent-factory/src/plan/architect.ts:52-56` |
| [`cutOffTurns`](#interface-cutOffTurns) | function | ×2 | ×2 | How many of the architect's latest turns in a row died without an end; 0 while its runner lives or once its latest turn… | `packages/agent-factory/src/plan/architect.ts:85-89` |
| [`MAX_CUT_OFF_TURNS`](#interface-MAX_CUT_OFF_TURNS) | constant | ×1 | ×1 | How many turns in a row may be cut off before the factory stops starting the architect again by itself. | `packages/agent-factory/src/plan/architect.ts:82` |
| [`architectContracts`](#interface-architectContracts) | function | ×1 | ×1 | The contracts of each specification from the store's last done architect turn; empty before one. | `packages/agent-factory/src/plan/architect.ts:102-105` |
| [`architectsDir`](#interface-architectsDir) | unknown | ×1 | ×1 |  | `packages/agent-factory/src/plan/architect.ts` |
| [`runArchitect`](#interface-runArchitect) | function | ×1 | ×1 | Runs one architect turn between its `turn` and `end` events; answers why it failed, null when done. | `packages/agent-factory/src/plan/architect.ts:204-216` |
| [`startArchitect`](#interface-startArchitect) | function | ×1 | ×1 | Starts the store's detached architect runner; false when one lives. | `packages/agent-factory/src/plan/architect.ts:108-116` |

<a id="interface-architectJob"></a>

**`architectJob`** · `packages/agent-factory/src/plan/architect.ts:68-79` · constant · ×5 files · ×7 uses

```ts
export const architectJob: JobKind<ArchitectEvent[]>
```

The architect of a plan store as a detached job: its record is the store's `log.jsonl`.

<a id="interface-architectPending"></a>

**`architectPending`** · `packages/agent-factory/src/plan/architect.ts:93-99` · function · ×3 files · ×3 uses

```ts
export async function architectPending(store: string): Promise<boolean>
```

Whether the store's plan record asks for the architect and no turn of it ended done.

<a id="interface-readArchitectLog"></a>

**`readArchitectLog`** · `packages/agent-factory/src/plan/architect.ts` · unknown · ×3 files · ×3 uses

<a id="interface-ArchitectEvent"></a>

**`ArchitectEvent`** · `packages/agent-factory/src/plan/architect.ts:52-56` · type · ×2 files · ×2 uses

```ts
export type ArchitectEvent
```

<a id="interface-cutOffTurns"></a>

**`cutOffTurns`** · `packages/agent-factory/src/plan/architect.ts:85-89` · function · ×2 files · ×2 uses

```ts
export function cutOffTurns({ state, record: events }: Job<ArchitectEvent[]>): number
```

How many of the architect's latest turns in a row died without an end; 0 while its runner lives or once its latest turn ended.

<a id="interface-MAX_CUT_OFF_TURNS"></a>

**`MAX_CUT_OFF_TURNS`** · `packages/agent-factory/src/plan/architect.ts:82` · constant · ×1 files · ×1 uses

```ts
export const MAX_CUT_OFF_TURNS
```

How many turns in a row may be cut off before the factory stops starting the architect again by itself.

<a id="interface-architectContracts"></a>

**`architectContracts`** · `packages/agent-factory/src/plan/architect.ts:102-105` · function · ×1 files · ×1 uses

```ts
export async function architectContracts(store: string): Promise<SpecificationContracts[]>
```

The contracts of each specification from the store's last done architect turn; empty before one.

<a id="interface-architectsDir"></a>

**`architectsDir`** · `packages/agent-factory/src/plan/architect.ts` · unknown · ×1 files · ×1 uses

<a id="interface-runArchitect"></a>

**`runArchitect`** · `packages/agent-factory/src/plan/architect.ts:204-216` · function · ×1 files · ×1 uses

```ts
export async function runArchitect(input: ArchitectInput, log: (text: string) => void): Promise<string | null>
```

Runs one architect turn between its `turn` and `end` events; answers why it failed, null when done.

<a id="interface-startArchitect"></a>

**`startArchitect`** · `packages/agent-factory/src/plan/architect.ts:108-116` · function · ×1 files · ×1 uses

```ts
export async function startArchitect(store: string, origin: string | null): Promise<boolean>
```

Starts the store's detached architect runner; false when one lives.
