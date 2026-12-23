# `packages/agent-factory/src/wave/wave-build.ts`

The wave runner's look for orchestrating and building waves: starts tasks, task reviews and the orchestrator turn due.

Each look hands over verdicts, starts what may start, starts in the background the review of every task due whose review job does not run (reviews of different tasks run together), and, when no `turn` background job runs, picks one orchestrator turn: a coder's open question first, then a ruling, the orchestrating turn, a relay. After a question turn it reads the task anew and escalates to the supervisor only a question still waiting and not passed on.

Consumes:
- wave log and task views
- orchestrator.ts turns
- review-each.ts dueReviews and handOverVerdicts
- wave-process background jobs (`turn`, `reviewJob(taskId)`)

Provides:
- build(): one look of the wave runner
- rule(): a ruling turn

Invariants:
- Only one `turn` job per wave runs at a time (isJobRunning('turn')): a coder's question waits for the running orchestrating, ruling or relay turn
- At most one review job per task (isJobRunning(reviewJob(taskId))); a build step never starts a second review of a task whose review runs
- isOpenQuestion (picker) = isWaitingOnQuestion (waiting_answer, no live runner, a question) and no orchestrator note on the task since its state entry
- After a turn not cut short the task's state decides first: same question (same task id and `at`) still waiting -> one 'gave no answer' orchestrator note unless passed on; no longer waiting -> the coder's answer_wait span, also when it was passed on first
- The factory never sends tasks.message for the orchestrator; build takes no factory tool

## Directory

- [`packages/agent-factory/src/wave/`](../wave.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/task/output-limits.ts`](../task/output-limits.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](orchestrator.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](review-each.ts.md)
- [`packages/agent-factory/src/wave/wave-fixes.ts`](wave-fixes.ts.md)
- [`packages/agent-factory/src/wave/wave-process.ts`](wave-process.ts.md)
- [`packages/agent-factory/src/wave/wave-proof-gate.ts`](wave-proof-gate.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](wave-queue.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-task-start.ts`](wave-task-start.ts.md)
- [`packages/agent-factory/src/wave/wave-task-steps.ts`](wave-task-steps.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](wave-tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/wave/wave-runner.ts`](wave-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`build`](#interface-build) | function | ×1 | ×1 | One look at a wave `orchestrating` or `building`. A failed launch blocks a building wave (an orchestrating one leaves… | `packages/agent-factory/src/wave/wave-build.ts:52-89` |
| [`findingLine`](#interface-findingLine) | constant | ×1 | ×1 |  | `packages/agent-factory/src/wave/wave-build.ts:290` |
| [`rule`](#interface-rule) | function | ×1 | ×1 | One ruling turn of the plan's orchestrator on the block of `task` (null: the wave's rejection or failed suites),… | `packages/agent-factory/src/wave/wave-build.ts:328-333` |

<a id="interface-build"></a>

**`build`** · `packages/agent-factory/src/wave/wave-build.ts:52-89` · function · ×1 files · ×1 uses

```ts
export async function build(fold: WaveFold, planDocumentOf: PlanDocumentOf, recordClosing: RecordClosing): Promise<Next>
```

One look at a wave `orchestrating` or `building`. A failed launch blocks a building wave (an orchestrating one leaves
it to `building`); tasks that can never start while nothing else runs make the runner rest (the stage's detail names
them, once); an orchestrating wave that awaits the supervisor's answer rests until `waves.message` answers it.

<a id="interface-findingLine"></a>

**`findingLine`** · `packages/agent-factory/src/wave/wave-build.ts:290` · constant · ×1 files · ×1 uses

```ts
export const findingLine
```

<a id="interface-rule"></a>

**`rule`** · `packages/agent-factory/src/wave/wave-build.ts:328-333` · function · ×1 files · ×1 uses

```ts
export async function rule(fold: WaveFold, task: { id: string; key: string } | null, detail: string, recordClosing: RecordClosing): Promise<void>
```

One ruling turn of the plan's orchestrator on the block of `task` (null: the wave's rejection or failed suites), recorded as a `ruling`
once it ended: what it left unruled then reaches the supervisor (`notify.ts`). A turn cut short runs again.
- Its `orchestration_done` closing goes in an `orchestrated` event before the `ruling`, so the plan report reads the closing
  as it stands after the ruling; a ruling without one leaves the earlier closing standing
