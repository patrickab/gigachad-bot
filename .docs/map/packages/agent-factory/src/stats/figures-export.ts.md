# `packages/agent-factory/src/stats/figures-export.ts`

Exports the factory's figures as rows for programs that keep them: waves, tasks, agents, reviews, gates and messages.

This is the `figures.export` answer. It takes its figures from the same computations as the `insights` answer, from the waves' kept tables and from the workspaces' review logs.

Consumes:
- The stored waves, the run facts of all waves, the workspace review logs and the message history
- The measures, runtime, parallelism, task-time and launch computations of the insights sections

Provides:
- Rows for finished waves with a kept record, their tasks, agents and reviews, plus workspace reviews, gate runs and messages; `from` limits them to a period
- Lasting ids for review and gate rows, and the choice of waves and workspace reviews of a period, which the review records export reuses
- Review rows give findings only as counts per severity

Invariants:
- The id of a review or gate row is a hash of recorded values: changing what is hashed gives every row a program already stored a second copy
- A workspace review's id is its session id

Facts:
- An agent's launch figures are null for a wave the run facts do not cover
- A gate fact names a wave's task by its key; the row gives the task's id, or the recorded value when the wave has no such task
- A gate that did not pass counts as `failed` only when it was a failed check, else as `aborted`

## Directory

- [`packages/agent-factory/src/stats/`](../stats.md)

## Imports

- [`packages/agent-factory/src/agents/message-client.ts`](../agents/message-client.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](../base/release-roots.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/stats/insights-comparison.ts`](insights-comparison.ts.md)
- [`packages/agent-factory/src/stats/insights-roles.ts`](insights-roles.ts.md)
- [`packages/agent-factory/src/stats/insights-runtime.ts`](insights-runtime.ts.md)
- [`packages/agent-factory/src/stats/insights-task-times.ts`](insights-task-times.ts.md)
- [`packages/agent-factory/src/stats/insights.ts`](insights.ts.md)
- [`packages/agent-factory/src/stats/message-rows.ts`](message-rows.ts.md)
- [`packages/agent-factory/src/task/findings.ts`](../task/findings.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-log.ts`](../workspace/workspace-review-log.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-figures.ts`](../actions/actions-figures.ts.md)
- [`packages/agent-factory/src/stats/reviews-export.ts`](reviews-export.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WorkspaceReview`](#interface-WorkspaceReview) | type | ×1 | ×2 | A review of the workspace `workspace`. | `packages/agent-factory/src/stats/figures-export.ts:28` |
| [`figuresExport`](#interface-figuresExport) | function | ×1 | ×1 | `from`: ISO; only the waves, workspace reviews and gate runs that ended at or after it and `messageRows` since it, by… | `packages/agent-factory/src/stats/figures-export.ts:53-72` |
| [`periodStartMs`](#interface-periodStartMs) | function | ×1 | ×1 | The start of the period the `action` is asked for, in ms; without `from` it holds everything. | `packages/agent-factory/src/stats/figures-export.ts:31-33` |
| [`waveReviewId`](#interface-waveReviewId) | function | ×1 | ×3 | The lasting id of a wave's review: of one of its tasks or, without a task, of the wave itself. | `packages/agent-factory/src/stats/figures-export.ts:46-48` |
| [`wavesEndedSince`](#interface-wavesEndedSince) | function | ×1 | ×2 | The finished waves with a kept record that ended at or after `fromMs`. | `packages/agent-factory/src/stats/figures-export.ts:36-38` |
| [`workspaceReviewsSince`](#interface-workspaceReviewsSince) | function | ×1 | ×2 | The workspace reviews that ended at or after `fromMs`. | `packages/agent-factory/src/stats/figures-export.ts:41-43` |

<a id="interface-WorkspaceReview"></a>

**`WorkspaceReview`** · `packages/agent-factory/src/stats/figures-export.ts:28` · type · ×1 files · ×2 uses

```ts
export type WorkspaceReview
```

A review of the workspace `workspace`.

<a id="interface-figuresExport"></a>

**`figuresExport`** · `packages/agent-factory/src/stats/figures-export.ts:53-72` · function · ×1 files · ×1 uses

```ts
export async function figuresExport({ from }: { from?: string } = {}): Promise<FiguresExport>
```

`from`: ISO; only the waves, workspace reviews and gate runs that ended at or after it and `messageRows` since it, by default all.

<a id="interface-periodStartMs"></a>

**`periodStartMs`** · `packages/agent-factory/src/stats/figures-export.ts:31-33` · function · ×1 files · ×1 uses

```ts
export function periodStartMs(action: string, from: string | undefined): number
```

The start of the period the `action` is asked for, in ms; without `from` it holds everything.

<a id="interface-waveReviewId"></a>

**`waveReviewId`** · `packages/agent-factory/src/stats/figures-export.ts:46-48` · function · ×1 files · ×3 uses

```ts
export function waveReviewId(wave: string, review: WaveTaskReview | WaveFinalReview): string
```

The lasting id of a wave's review: of one of its tasks or, without a task, of the wave itself.

<a id="interface-wavesEndedSince"></a>

**`wavesEndedSince`** · `packages/agent-factory/src/stats/figures-export.ts:36-38` · function · ×1 files · ×2 uses

```ts
export function wavesEndedSince(files: readonly WaveFile[], fromMs: number): (WaveFile & { fold: EndedFold })[]
```

The finished waves with a kept record that ended at or after `fromMs`.

<a id="interface-workspaceReviewsSince"></a>

**`workspaceReviewsSince`** · `packages/agent-factory/src/stats/figures-export.ts:41-43` · function · ×1 files · ×2 uses

```ts
export async function workspaceReviewsSince(fromMs: number): Promise<WorkspaceReview[]>
```

The workspace reviews that ended at or after `fromMs`.
