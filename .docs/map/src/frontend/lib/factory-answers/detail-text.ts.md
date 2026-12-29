# `src/frontend/lib/factory-answers/detail-text.ts`

Generated copy of the factory's code that words task messages, reviews, orchestrator work and plan stage as markdown.

The agent factory's own views and the frontend show the same texts about a task, wave or plan, so the factory's source is copied here instead of being written twice. It does no I/O; page titles, facts lines and cost formats are left to the caller.

Consumes:
- packages/agent-factory/src/detail-text.ts, copied by scripts/sync-factory-answers.sh
- The answer types of answers.ts: timeline entries, reviews, findings, orchestrator view and plan stage

Provides:
- Markdown of a task's brief, final message, open question and message history
- Markdown of a wave's task and wave reviews, and of an orchestrator's contracts, tasks and questions
- A one-line text of a plan's stage

Invariants:
- Never edit by hand: change the factory's source and rerun the sync script
- It imports only answers.ts

Facts:
- The message history leaves out the first user message (it is the brief), all but the last of consecutive coder messages, passed gates and approving reviews
- A failed gate shows only the last 15 lines of its output
- Timeline entry data is looked up field by field because it may come from an older factory
- A plan stage without the matching landing or failure record reads as `open`
- Times are shown as local hours and minutes, without a date

## Directory

- [`src/frontend/lib/factory-answers/`](../factory-answers.md)

## Imports

- [`src/frontend/lib/factory-answers/answers.ts`](answers.ts.md)

## Imported by

- [`src/frontend/features/factory/factoryDetail.ts`](../../features/factory/factoryDetail.ts.md)
- [`src/frontend/features/factory/taskBrief.ts`](../../features/factory/taskBrief.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`orchestratorText`](#interface-orchestratorText) | function | ×1 | ×1 | The contracts an orchestrator wrote, the tasks it wrote and the questions it was asked with its answers. | `src/frontend/lib/factory-answers/detail-text.ts:52-58` |
| [`planStageText`](#interface-planStageText) | function | ×1 | ×1 | The plan's stage in one line. | `src/frontend/lib/factory-answers/detail-text.ts:61-65` |
| [`reviewsText`](#interface-reviewsText) | function | ×1 | ×1 | A wave's task reviews, then its own passes, each in the given order. | `src/frontend/lib/factory-answers/detail-text.ts:44-49` |
| [`section`](#interface-section) | function | ×1 | ×1 |  | `src/frontend/lib/factory-answers/detail-text.ts:20-22` |
| [`taskText`](#interface-taskText) | function | ×1 | ×1 | A task's brief, final message and open question, then what was said to and by its agent, oldest first: every message to… | `src/frontend/lib/factory-answers/detail-text.ts:116-130` |
| [`MessageBlock`](#interface-MessageBlock) | type | ×0 | ×0 | One block of a task's messages section: heading line, then text; `round` 0 before its first round. | `src/frontend/lib/factory-answers/detail-text.ts:75` |
| [`briefText`](#interface-briefText) | function | ×0 | ×0 | The request a task's agent started with. | `src/frontend/lib/factory-answers/detail-text.ts:106-109` |
| [`clock`](#interface-clock) | function | ×0 | ×0 | ` · HH:MM` of an ISO time in local time, "" when it does not parse. | `src/frontend/lib/factory-answers/detail-text.ts:15-18` |
| [`messageBlocks`](#interface-messageBlocks) | function | ×0 | ×0 | What was said to and by a task's agent, each failed gate and each rejecting review, oldest first. | `src/frontend/lib/factory-answers/detail-text.ts:78-103` |

<a id="interface-orchestratorText"></a>

**`orchestratorText`** · `src/frontend/lib/factory-answers/detail-text.ts:52-58` · function · ×1 files · ×1 uses

```ts
export function orchestratorText({ contracts, tasks, questions }: Pick<OrchestratorView, "contracts" | "tasks" | "questions">): string
```

The contracts an orchestrator wrote, the tasks it wrote and the questions it was asked with its answers.

<a id="interface-planStageText"></a>

**`planStageText`** · `src/frontend/lib/factory-answers/detail-text.ts:61-65` · function · ×1 files · ×1 uses

```ts
export function planStageText({ stage, landed, landingFailure }: Pick<PlanStageFields, "stage" | "landed" | "landingFailure">): string
```

The plan's stage in one line.

<a id="interface-reviewsText"></a>

**`reviewsText`** · `src/frontend/lib/factory-answers/detail-text.ts:44-49` · function · ×1 files · ×1 uses

```ts
export function reviewsText(taskReviews: readonly (WaveReview & { key: string })[], waveReviews: readonly WaveReview[]): string
```

A wave's task reviews, then its own passes, each in the given order.

<a id="interface-section"></a>

**`section`** · `src/frontend/lib/factory-answers/detail-text.ts:20-22` · function · ×1 files · ×1 uses

```ts
export function section(title: string, items: readonly string[], separator = "\n\n"): string
```

<a id="interface-taskText"></a>

**`taskText`** · `src/frontend/lib/factory-answers/detail-text.ts:116-130` · function · ×1 files · ×1 uses

```ts
export function taskText(task: {
  entries: readonly ShownEntry[];
  role: TaskRole;
  /** Null while the task is unfinished. */
  finalMessage: string | null;
  openQuestion: string | null;
}): string
```

A task's brief, final message and open question, then what was said to and by its agent, oldest first: every message
to it but the request (`→`), its questions and the message that ended each of its turns (`←`), each failed gate and
each rejecting review (`→`).

<a id="interface-MessageBlock"></a>

**`MessageBlock`** · `src/frontend/lib/factory-answers/detail-text.ts:75` · type · ×0 files · ×0 uses

```ts
export type MessageBlock
```

One block of a task's messages section: heading line, then text; `round` 0 before its first round.

<a id="interface-briefText"></a>

**`briefText`** · `src/frontend/lib/factory-answers/detail-text.ts:106-109` · function · ×0 files · ×0 uses

```ts
export function briefText(entries: readonly ShownEntry[]): string
```

The request a task's agent started with.

<a id="interface-clock"></a>

**`clock`** · `src/frontend/lib/factory-answers/detail-text.ts:15-18` · function · ×0 files · ×0 uses

```ts
export function clock(at: string): string
```

` · HH:MM` of an ISO time in local time, "" when it does not parse.

<a id="interface-messageBlocks"></a>

**`messageBlocks`** · `src/frontend/lib/factory-answers/detail-text.ts:78-103` · function · ×0 files · ×0 uses

```ts
export function messageBlocks(entries: readonly ShownEntry[], role: TaskRole): MessageBlock[]
```

What was said to and by a task's agent, each failed gate and each rejecting review, oldest first.
