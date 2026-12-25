# `packages/agent-factory/src/detail-text.ts`

`agent-factory/detail-text`: the markdown a person reads about a task's messages, a wave's orchestrator and its…

## Directory

- [`packages/agent-factory/src/`](../src.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](answers.ts.md)

## Imported by

- [`packages/agent-factory/src/views/task-detail.ts`](views/task-detail.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`clock`](#interface-clock) | function | ×1 | ×1 | ` · HH:MM` of an ISO time in local time, "" when it does not parse. | `packages/agent-factory/src/detail-text.ts:14-17` |
| [`orchestratorText`](#interface-orchestratorText) | function | ×1 | ×1 | The contracts an orchestrator wrote, the tasks it wrote and the questions it was asked with its answers. | `packages/agent-factory/src/detail-text.ts:50-56` |
| [`reviewsText`](#interface-reviewsText) | function | ×1 | ×1 | A wave's task reviews, then its own passes, each in the given order. | `packages/agent-factory/src/detail-text.ts:42-47` |
| [`section`](#interface-section) | function | ×1 | ×4 |  | `packages/agent-factory/src/detail-text.ts:19-21` |
| [`taskText`](#interface-taskText) | function | ×1 | ×1 | A task's brief, final message and open question, then what was said to and by its agent, oldest first: every message to… | `packages/agent-factory/src/detail-text.ts:96-111` |

<a id="interface-clock"></a>

**`clock`** · `packages/agent-factory/src/detail-text.ts:14-17` · function · ×1 files · ×1 uses

```ts
export function clock(at: string): string
```

` · HH:MM` of an ISO time in local time, "" when it does not parse.

<a id="interface-orchestratorText"></a>

**`orchestratorText`** · `packages/agent-factory/src/detail-text.ts:50-56` · function · ×1 files · ×1 uses

```ts
export function orchestratorText({ contracts, tasks, questions }: Pick<OrchestratorView, "contracts" | "tasks" | "questions">): string
```

The contracts an orchestrator wrote, the tasks it wrote and the questions it was asked with its answers.

<a id="interface-reviewsText"></a>

**`reviewsText`** · `packages/agent-factory/src/detail-text.ts:42-47` · function · ×1 files · ×1 uses

```ts
export function reviewsText(taskReviews: readonly (WaveReview & { key: string })[], waveReviews: readonly WaveReview[]): string
```

A wave's task reviews, then its own passes, each in the given order.

<a id="interface-section"></a>

**`section`** · `packages/agent-factory/src/detail-text.ts:19-21` · function · ×1 files · ×4 uses

```ts
export function section(title: string, items: readonly string[], separator = "\n\n"): string
```

<a id="interface-taskText"></a>

**`taskText`** · `packages/agent-factory/src/detail-text.ts:96-111` · function · ×1 files · ×1 uses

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
