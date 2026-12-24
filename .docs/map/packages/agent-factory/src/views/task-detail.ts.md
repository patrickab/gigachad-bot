# `packages/agent-factory/src/views/task-detail.ts`

Writes the readable markdown page of one task, or of a wave's orchestrator or reviewer, or a plan's architect.

A person who opens a row of the factory panel reads this page: what the agent was asked, what was said to and by it, and what came out; of a coder that ran as an engine thread the timeline holds no messages, only the factory's own entries. Raw session logs would bury that, so only the messages that matter are kept.

Consumes:
- A task's view and its recorded timeline
- The orchestrator's view, the wave's reviews and the architect's event log

Provides:
- For a task: brief, final message, open question, then messages oldest first with failed gates and rejecting reviews
- For an orchestrator: its contracts, its tasks and the coders' questions with their answers, one without an answer too; for a reviewer: every review with findings and UI checks; for an architect: its turns, last decisions and contracts per specification

Invariants:
- Pure: no I/O
- The first user message in the timeline is the brief and is left out of the messages

Facts:
- Of several coder messages in a row only the last is shown: it is the one that ended the turn, or the latest so far of a turn still open
- The final message appears only once the task is in a final state
- The reviewer's cost is the sum over its review records
- Only the last 15 lines of a failed gate's output are shown

## Directory

- [`packages/agent-factory/src/views/`](../views.md)

## Imports

- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/task/gates.ts`](../task/gates.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/task-detail-tui.ts`](../pi/task-detail-tui.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`architectDetail`](#interface-architectDetail) | function | ×1 | ×1 |  | `packages/agent-factory/src/views/task-detail.ts:128-143` |
| [`orchestratorDetail`](#interface-orchestratorDetail) | function | ×1 | ×2 |  | `packages/agent-factory/src/views/task-detail.ts:101-109` |
| [`reviewerDetail`](#interface-reviewerDetail) | function | ×1 | ×1 |  | `packages/agent-factory/src/views/task-detail.ts:118-126` |
| [`taskDetail`](#interface-taskDetail) | function | ×1 | ×1 |  | `packages/agent-factory/src/views/task-detail.ts:78-93` |

<a id="interface-architectDetail"></a>

**`architectDetail`** · `packages/agent-factory/src/views/task-detail.ts:128-143` · function · ×1 files · ×1 uses

```ts
export function architectDetail(store: string, events: readonly ArchitectEvent[]): string
```

<a id="interface-orchestratorDetail"></a>

**`orchestratorDetail`** · `packages/agent-factory/src/views/task-detail.ts:101-109` · function · ×1 files · ×2 uses

```ts
export function orchestratorDetail(view: OrchestratorView): string
```

<a id="interface-reviewerDetail"></a>

**`reviewerDetail`** · `packages/agent-factory/src/views/task-detail.ts:118-126` · function · ×1 files · ×1 uses

```ts
export function reviewerDetail(wave: Pick<WaveView, "tag" | "reviews"> & { taskReviews: readonly WaveTaskReview[] }): string
```

<a id="interface-taskDetail"></a>

**`taskDetail`** · `packages/agent-factory/src/views/task-detail.ts:78-93` · function · ×1 files · ×1 uses

```ts
export function taskDetail(view: TaskView, entries: readonly TimelineEntry[], name?: string): string
```
