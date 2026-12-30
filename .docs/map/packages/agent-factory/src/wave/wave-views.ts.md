# `packages/agent-factory/src/wave/wave-views.ts`

Builds what clients see of a wave: its stage, tasks, agents, cost, allowed actions and whether it needs attention.

A wave's log alone does not say whether its runner lives, what its tasks are doing or what its agents spent. This file joins those sources into one picture, which the user interface, the notifier and the wait action read, so they agree on when a wave rests or needs the supervisor; the runner's steps read their tasks' states from it but decide themselves when to rest.

Consumes:
- The wave's folded state, its task records and sessions, and its scouts
- The open waves, for which of them wait for this wave: they block its removal and are named with its standstill
- The judgement of wave-tasks.ts on whether the wave stands still
- Agent records, the only source for which sessions belong to an orchestrator, reviewer or scout; a task's agent has the session its task record names
- The runner's lock, for whether the wave runs or starts
- The core budget and the pi-slot queue, for what the wave's runner waits for
- The noted rate-limit waits of the reviewer's sessions

Provides:
- One definition of a wave at rest and of a wave that needs the supervisor
- A wave's standstill, and as `stuck` that it stands still and its orchestrator, if any, was told
- Beside the view, the tasks that hold a standstill, also while an orchestrator turn runs, so the notifier can hold their own notices back
- One row builder for every kind of agent, so all listings show the same figures
- Which of waves.add, waves.retry, waves.cancel and waves.remove the wave allows now
- A review as published, for the wave's own reviews and for the task reviews of the wave detail: without the earlier findings, answers and rulings that only later steps of the wave read
- Who made a wave's change, for the record of landed commits: its orchestrator's session and the coders of its done tasks

Invariants:
- The runner's liveness is read before the log: the other order would show a wave that just merged as interrupted
- A lock held before its runner has it keeps a wave from counting as interrupted, since it is starting; it does not count as running yet, and a queued wave is judged without it
- The allowed actions repeat the own checks of adding, cancelling and removing and must change together with them; retrying asks this list itself
- Waves handed to a look must include every open one: a missing open wave that waits for the looked-at wave would let it show as removable
- Nothing above wave/ is imported; answers that join plans, brainstorms and the tree live in src/views/

Facts:
- The client's view is the folded state minus the fields named one by one in lookWave: a new field of that state reaches clients unless it is added there
- A review's record reaches clients with every field that is not named for removal in the published-review function, so a new internal field of a review must be added there
- A wave shows no standstill while a turn of its orchestrator runs
- A stuck wave without a runner is not interrupted, with one exception: its cause is a task whose runner died and the wave's runner has not recorded that standstill, so `waves.retry` can take the work up
- A started task whose record was removed or is invalid counts as cancelled and its usage as unknown, not zero
- A queued wave does not rest, also behind a cancelled upstream, unless it counts as interrupted because nothing holds it back and no runner is left to poke it
- The reviewer is one agent over all its sessions: its usage is summed, its context is that of the session launched last
- The reviewer's silence time is null while one of its sessions waits for a rate limit to reset
- Wave listings pass in the waves they already read, else each look reads the open ones again; the looks that share one list also share the goals and plans read for the links
- Task records are read by the ids the wave names, never all
- A task listing hands in the waves its caller read already; any other wave is read once however many of its tasks are listed
- While a conflict's task holds other pending tasks back, the shown detail says so in place of the recorded one
- `after`, `stackedOn` and the detail of a waiting wave are computed from its upstreams on each look; a final wave only names them for `after`, without judging their states, which runs git

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/agents/rate-limit-wait.ts`](../agents/rate-limit-wait.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/landed-commits.ts`](../base/landed-commits.ts.md)
- [`packages/agent-factory/src/base/lock.ts`](../base/lock.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pool/core-budget.ts`](../pool/core-budget.ts.md)
- [`packages/agent-factory/src/pool/pi-slots.ts`](../pool/pi-slots.ts.md)
- [`packages/agent-factory/src/task/findings.ts`](../task/findings.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave-graph/upstreams.ts`](../wave-graph/upstreams.ts.md)
- [`packages/agent-factory/src/wave/orchestrator-session.ts`](orchestrator-session.ts.md)
- [`packages/agent-factory/src/wave/wave-links.ts`](wave-links.ts.md)
- [`packages/agent-factory/src/wave/wave-questions.ts`](wave-questions.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](wave-queue.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](wave-tasks.ts.md)

## Imported by

- [`packages/agent-factory/scripts/measure-looks.ts`](../../scripts/measure-looks.ts.md)
- [`packages/agent-factory/src/actions/actions-tasks.ts`](../actions/actions-tasks.ts.md)
- [`packages/agent-factory/src/notify/decisions.ts`](../notify/decisions.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-points.ts`](../plan/plan-points.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](../plan/plan-standing.ts.md)
- [`packages/agent-factory/src/plan/plan-views.ts`](../plan/plan-views.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](../stats/insights.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](../views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/plan-answer.ts`](../views/plan-answer.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](../views/tree-input.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](../views/view-fixtures.ts.md)
- [`packages/agent-factory/src/views/view-rows.ts`](../views/view-rows.ts.md)
- [`packages/agent-factory/src/views/wave-answers.ts`](../views/wave-answers.ts.md)
- [`packages/agent-factory/src/wave/coder-delivery.ts`](coder-delivery.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](review-each.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-cancel.ts`](wave-cancel.ts.md)
- [`packages/agent-factory/src/wave/wave-declare.ts`](wave-declare.ts.md)
- [`packages/agent-factory/src/wave/wave-kept.ts`](wave-kept.ts.md)
- [`packages/agent-factory/src/wave/wave-message.ts`](wave-message.ts.md)
- [`packages/agent-factory/src/wave/wave-remove.ts`](wave-remove.ts.md)
- [`packages/agent-factory/src/wave/wave-retry.ts`](wave-retry.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](wave-review.ts.md)
- [`packages/agent-factory/src/wave/wave-sync.ts`](wave-sync.ts.md)
- [`packages/agent-factory/src/wave/wave-table.ts`](wave-table.ts.md)
- [`packages/agent-factory/src/wave/wave-task-start.ts`](wave-task-start.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](wave-update.ts.md)
- [`packages/agent-factory/src/wave/wave-wait.ts`](wave-wait.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`lookWave`](#interface-lookWave) | function | ×20 | ×31 | The wave `id` as clients see it: its fold, its tasks' states and usage, whether its runner lives, its agents and runs.… | `packages/agent-factory/src/wave/wave-views.ts:195-265` |
| [`waveTaskViews`](#interface-waveTaskViews) | function | ×11 | ×16 | The looks of the wave's started tasks by key (`taskLook`), with their views and wall time by state as maps of their… | `packages/agent-factory/src/wave/wave-views.ts:82-105` |
| [`taskView`](#interface-taskView) | function | ×9 | ×18 |  | `packages/agent-factory/src/wave/wave-views.ts:53-55` |
| [`WaveLook`](#interface-WaveLook) | type | ×8 | ×18 | A wave's view and the log it was folded from (a notice keys on it), its agents, when it left the queue and when it… | `packages/agent-factory/src/wave/wave-views.ts:137` |
| [`taskWave`](#interface-taskWave) | function | ×3 | ×6 | What the task's view reads of its wave (`TaskWave`): null outside one, `removed` when its wave is gone. `known`: the… | `packages/agent-factory/src/wave/wave-views.ts:41-51` |
| [`byStarted`](#interface-byStarted) | function | ×2 | ×2 |  | `packages/agent-factory/src/wave/wave-views.ts:165-167` |
| [`scoutAgentRow`](#interface-scoutAgentRow) | function | ×2 | ×3 |  | `packages/agent-factory/src/wave/wave-views.ts:377-383` |
| [`waveAuthors`](#interface-waveAuthors) | function | ×2 | ×2 | Who made the wave's change (contract landed-commits): its orchestrator's session, and the coders of its merged tasks. | `packages/agent-factory/src/wave/wave-views.ts:320-329` |
| [`waveNeedsAttention`](#interface-waveNeedsAttention) | function | ×2 | ×2 | It waits for the supervisor (invariant 8): resting `blocked` or interrupted, or stuck (whether or not its runner has… | `packages/agent-factory/src/wave/wave-views.ts:125-127` |
| [`RunPlace`](#interface-RunPlace) | type | ×1 | ×2 | Where a run belongs (contract wave-metrics-specification-39/runs). | `packages/agent-factory/src/wave/wave-views.ts:158` |
| [`agentRow`](#interface-agentRow) | function | ×1 | ×1 | The one row builder of every agent, its run (`AgentRun`, contract `metrics`) included: `handle` (`&lt;type>:&lt;id>`, the… | `packages/agent-factory/src/wave/wave-views.ts:148-152` |
| [`coderRow`](#interface-coderRow) | function | ×1 | ×1 | A started task's agent (coder or documenter), named by its key: its own usage and its time in state `running`. | `packages/agent-factory/src/wave/wave-views.ts:371-375` |
| [`listedTasks`](#interface-listedTasks) | function | ×1 | ×2 | The listed views of `records`, each wave read once however many of its tasks are listed; one of `readWaves`, which the… | `packages/agent-factory/src/wave/wave-views.ts:58-67` |
| [`publishedReview`](#interface-publishedReview) | function | ×1 | ×1 | A wave's or its task's review as published: without what only its later steps read. | `packages/agent-factory/src/wave/wave-views.ts:70-72` |
| [`sessionPart`](#interface-sessionPart) | constant | ×1 | ×1 | What a row takes from a session file it has: its own calls, a session without a call has zero usage. | `packages/agent-factory/src/wave/wave-views.ts:155` |
| [`waveLookRests`](#interface-waveLookRests) | function | ×1 | ×1 | No runner lives and nothing moves the wave on by itself: its stage is a resting one, it is interrupted, or it is stuck… | `packages/agent-factory/src/wave/wave-views.ts:117-119` |

<a id="interface-lookWave"></a>

**`lookWave`** · `packages/agent-factory/src/wave/wave-views.ts:195-265` · function · ×20 files · ×31 uses

```ts
export async function lookWave(id: string, known?: readonly FoldedWave[]): Promise<WaveLook>
```

The wave `id` as clients see it: its fold, its tasks' states and usage, whether its runner lives, its agents and
runs. `known`: waves read already, every open one among them (else the open ones are read). Final ones are not needed:
they neither wait for this wave nor block its removal, and `waveUpstreams` reads each wave it misses there.

<a id="interface-waveTaskViews"></a>

**`waveTaskViews`** · `packages/agent-factory/src/wave/wave-views.ts:82-105` · function · ×11 files · ×16 uses

```ts
export async function waveTaskViews(
  fold: WaveFold,
): Promise<{ states: TaskStates; looks: Map<string, TaskLook>; views: Map<string, TaskView>; spents: Map<string, Spent<State | "gates">["ms"]>; missing: WaveFold["tasks"] }>
```

The looks of the wave's started tasks by key (`taskLook`), with their views and wall time by state as maps of their
own. A started task whose record is gone (removed) or invalid counts as `cancelled`, it never finishes, and is listed in
`missing`: its agent's usage is unknown.

<a id="interface-taskView"></a>

**`taskView`** · `packages/agent-factory/src/wave/wave-views.ts:53-55` · function · ×9 files · ×18 uses

```ts
export async function taskView(record: TaskRecord): Promise<TaskView>
```

<a id="interface-WaveLook"></a>

**`WaveLook`** · `packages/agent-factory/src/wave/wave-views.ts:137` · type · ×8 files · ×18 uses

```ts
export type WaveLook
```

A wave's view and the log it was folded from (a notice keys on it), its agents, when it left the queue and when it
reached its final stage. `orchestrator`: its session read once for the look, null before its first turn. `runs`: its
agents' runs and the unknown runs of tasks whose record is gone; `unknown`: the runs of unknown usage. `taskLooks`:
its started tasks' looks by key. `lastFacts`: the time of the last fact its records hold of each agent's run, by
handle (`waveLastFacts`); an agent without one is absent. `standstillKeys`: the tasks that hold a wave that stands
still, also while an orchestrator turn runs; empty when it does not.

<a id="interface-taskWave"></a>

**`taskWave`** · `packages/agent-factory/src/wave/wave-views.ts:41-51` · function · ×3 files · ×6 uses

```ts
export async function taskWave(record: TaskRecord, known?: WaveFold): Promise<TaskWave>
```

What the task's view reads of its wave (`TaskWave`): null outside one, `removed` when its wave is gone. `known`: the
fold the caller read already (`waveTaskViews`).

<a id="interface-byStarted"></a>

**`byStarted`** · `packages/agent-factory/src/wave/wave-views.ts:165-167` · function · ×2 files · ×2 uses

```ts
export function byStarted<Row extends AgentRow>(rows: Row[]): Row[]
```

<a id="interface-scoutAgentRow"></a>

**`scoutAgentRow`** · `packages/agent-factory/src/wave/wave-views.ts:377-383` · function · ×2 files · ×3 uses

```ts
export function scoutAgentRow({ view, usage, context, firstTurn, sessionIds }: ScoutRead, place: RunPlace, tag: string | null): AgentRow
```

<a id="interface-waveAuthors"></a>

**`waveAuthors`** · `packages/agent-factory/src/wave/wave-views.ts:320-329` · function · ×2 files · ×2 uses

```ts
export async function waveAuthors({ fold, events }: WaveFile): Promise<Pick<LandedCommit, "orchestrator" | "coders">>
```

Who made the wave's change (contract landed-commits): its orchestrator's session, and the coders of its merged tasks.

<a id="interface-waveNeedsAttention"></a>

**`waveNeedsAttention`** · `packages/agent-factory/src/wave/wave-views.ts:125-127` · function · ×2 files · ×2 uses

```ts
export function waveNeedsAttention(look: { view: WaveView }): boolean
```

It waits for the supervisor (invariant 8): resting `blocked` or interrupted, or stuck (whether or not its runner has
rested yet).

<a id="interface-RunPlace"></a>

**`RunPlace`** · `packages/agent-factory/src/wave/wave-views.ts:158` · type · ×1 files · ×2 uses

```ts
export type RunPlace
```

Where a run belongs (contract wave-metrics-specification-39/runs).

<a id="interface-agentRow"></a>

**`agentRow`** · `packages/agent-factory/src/wave/wave-views.ts:148-152` · function · ×1 files · ×1 uses

```ts
export function agentRow(handle: string, caller: CallerPart, sessions: SessionPart): AgentRow
```

The one row builder of every agent, its run (`AgentRun`, contract `metrics`) included: `handle` (`<type>:<id>`, the
handle of its agent records) names it and its type; `cacheHit` from its usage.

<a id="interface-coderRow"></a>

**`coderRow`** · `packages/agent-factory/src/wave/wave-views.ts:371-375` · function · ×1 files · ×1 uses

```ts
export function coderRow(key: string, { view, ownUsage, firstTurnUsage, spent }: TaskLook, place: RunPlace, tag: string | null): AgentRow
```

A started task's agent (coder or documenter), named by its key: its own usage and its time in state `running`.

<a id="interface-listedTasks"></a>

**`listedTasks`** · `packages/agent-factory/src/wave/wave-views.ts:58-67` · function · ×1 files · ×2 uses

```ts
export async function listedTasks(records: readonly TaskRecord[], readWaves: readonly FoldedWave[] = []): Promise<ListedTask[]>
```

The listed views of `records`, each wave read once however many of its tasks are listed; one of `readWaves`, which the caller read already, not again.

<a id="interface-publishedReview"></a>

**`publishedReview`** · `packages/agent-factory/src/wave/wave-views.ts:70-72` · function · ×1 files · ×1 uses

```ts
export function publishedReview<Review extends JudgedReview>({ answers: _answers, earlier: _earlier, ruled: _ruled, ...review }: Review)
```

A wave's or its task's review as published: without what only its later steps read.

<a id="interface-sessionPart"></a>

**`sessionPart`** · `packages/agent-factory/src/wave/wave-views.ts:155` · constant · ×1 files · ×1 uses

```ts
export const sessionPart
```

What a row takes from a session file it has: its own calls, a session without a call has zero usage.

<a id="interface-waveLookRests"></a>

**`waveLookRests`** · `packages/agent-factory/src/wave/wave-views.ts:117-119` · function · ×1 files · ×1 uses

```ts
export function waveLookRests({ view }: { view: WaveView }): boolean
```

No runner lives and nothing moves the wave on by itself: its stage is a resting one, it is interrupted, or it is
stuck (it stands still and its orchestrator, if any, was told). A queued wave does not rest: it starts once its
upstreams let it, also behind a cancelled one, whose goal can get a new wave.
