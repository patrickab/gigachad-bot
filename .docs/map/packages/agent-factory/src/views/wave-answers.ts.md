# `packages/agent-factory/src/views/wave-answers.ts`

The answers of `waves.get` (`waveDetail`) and `waves.list` (`listWaveAnswer`): wave looks (`wave-views.ts`) joined with…

## Directory

- [`packages/agent-factory/src/views/`](../views.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/feedback.ts`](../plan/feedback.ts.md)
- [`packages/agent-factory/src/task/task-shape.ts`](../task/task-shape.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](tree-input.ts.md)
- [`packages/agent-factory/src/views/view-rows.ts`](view-rows.ts.md)
- [`packages/agent-factory/src/wave/orchestrator-session.ts`](../wave/orchestrator-session.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-waves.ts`](../actions/actions-waves.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`listWaveAnswer`](#interface-listWaveAnswer) | function | ×1 | ×1 | `waves.list`'s answer. | `packages/agent-factory/src/views/wave-answers.ts:47-69` |
| [`waveDetail`](#interface-waveDetail) | function | ×1 | ×1 | `waves.get`'s answer: the wave's view with its contracts, feedback, task reviews and each task's request and files, its… | `packages/agent-factory/src/views/wave-answers.ts:21-31` |
| [`WaveListing`](#interface-WaveListing) | interface | ×0 | ×0 | What `waves.list` narrows its listing by; `repo` a primary checkout. | `packages/agent-factory/src/views/wave-answers.ts:34-44` |

<a id="interface-listWaveAnswer"></a>

**`listWaveAnswer`** · `packages/agent-factory/src/views/wave-answers.ts:47-69` · function · ×1 files · ×1 uses

```ts
export async function listWaveAnswer(listing: WaveListing): Promise<WavesListAnswer>
```

`waves.list`'s answer.

<a id="interface-waveDetail"></a>

**`waveDetail`** · `packages/agent-factory/src/views/wave-answers.ts:21-31` · function · ×1 files · ×1 uses

```ts
export async function waveDetail(id: string)
```

`waves.get`'s answer: the wave's view with its contracts, feedback, task reviews and each task's request and files, its agents and what their numbers could not know.

<a id="interface-WaveListing"></a>

**`WaveListing`** · `packages/agent-factory/src/views/wave-answers.ts:34-44` · interface · ×0 files · ×0 uses

```ts
export interface WaveListing
```

What `waves.list` narrows its listing by; `repo` a primary checkout.
