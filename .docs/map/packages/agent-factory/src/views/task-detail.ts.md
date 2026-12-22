# `packages/agent-factory/src/views/task-detail.ts`

A task for its reader, as markdown: its brief, its final message once it is finished, then what was said to and by its…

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
