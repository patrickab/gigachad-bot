# `packages/agent-factory/src/wave-graph/upstreams.ts`

Rules of the upstreams a wave waits for: which wave stands for a goal, what holds a step back and how it reads.

Joins goal links with waves (groups of coding tasks landed together). It only computes on values: the caller looks up each upstream and its state, and the wording of waiting and stuck states lies in the waiting rules beside it.

Consumes:
- The goal link rules for which states let a step pass
- Upstreams as looked up by the caller, with the few fields of a wave the rules read

Provides:
- A goal's current wave: the newest one serving it that is not cancelled, else the newest cancelled one
- A wave that serves goals takes its upstreams from their links; any other wave names them in its own `after`
- An upstream is lost when cancelled or deleted, and stands still when lost or its wave is blocked
- The name a person reads for an upstream: wave tag or goal, its plan, and why it does not go on by itself

Invariants:
- A wave id has the 36-character shape of a task id and no goal id does: that shape tells a wave upstream from a goal upstream
- Waves are passed to the current-wave pick oldest first

Facts:
- An upstream in state `open` with no wave reads as one whose wave cannot be read
- Removing duplicate upstreams keeps the last entry of each id

## Directory

- [`packages/agent-factory/src/wave-graph/`](../wave-graph.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/wave-graph/goal-links.ts`](goal-links.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/graph.ts`](../plan/graph.ts.md)
- [`packages/agent-factory/src/plan/plan-approval.ts`](../plan/plan-approval.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](../plan/plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-landing.ts`](../plan/plan-landing.ts.md)
- [`packages/agent-factory/src/plan/plan-stage.ts`](../plan/plan-stage.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](../plan/plan-standing.ts.md)
- [`packages/agent-factory/src/plan/plan-startable.ts`](../plan/plan-startable.ts.md)
- [`packages/agent-factory/src/plan/work-graph.ts`](../plan/work-graph.ts.md)
- [`packages/agent-factory/src/views/plan-answer.ts`](../views/plan-answer.ts.md)
- [`packages/agent-factory/src/wave-graph/waiting.ts`](waiting.ts.md)
- [`packages/agent-factory/src/wave/wave-build.ts`](../wave/wave-build.ts.md)
- [`packages/agent-factory/src/wave/wave-links.ts`](../wave/wave-links.ts.md)
- [`packages/agent-factory/src/wave/wave-queue.ts`](../wave/wave-queue.ts.md)
- [`packages/agent-factory/src/wave/wave-remove.ts`](../wave/wave-remove.ts.md)
- [`packages/agent-factory/src/wave/wave-retry.ts`](../wave/wave-retry.ts.md)
- [`packages/agent-factory/src/wave/wave-review.ts`](../wave/wave-review.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`upstreamsHolding`](#interface-upstreamsHolding) | function | ×11 | ×17 | The upstreams that still hold back `step`; empty: it may go on. | `packages/agent-factory/src/wave-graph/upstreams.ts:41-44` |
| [`servesGoals`](#interface-servesGoals) | constant | ×8 | ×15 | Whether the wave's upstreams follow from its goals' links; any other wave names them in `after`. | `packages/agent-factory/src/wave-graph/upstreams.ts:32` |
| [`upstreamText`](#interface-upstreamText) | function | ×5 | ×8 | How a person reads the upstream: its wave's tag, or the goal without one, its plan, and why it cannot go on by itself. | `packages/agent-factory/src/wave-graph/upstreams.ts:61-70` |
| [`currentWave`](#interface-currentWave) | function | ×4 | ×5 | The current wave of a goal among `waves`, oldest first: the newest that serves it and is not cancelled, else the newest… | `packages/agent-factory/src/wave-graph/upstreams.ts:35-38` |
| [`Upstream`](#interface-Upstream) | type | ×3 | ×13 |  | `packages/agent-factory/src/wave-graph/upstreams.ts:15-20` |
| [`distinctUpstreams`](#interface-distinctUpstreams) | function | ×2 | ×2 | One entry per upstream, however many goals link to it. | `packages/agent-factory/src/wave-graph/upstreams.ts:47-49` |
| [`isLost`](#interface-isLost) | constant | ×2 | ×2 | Whether the upstream was cancelled or deleted: nothing the factory does lets its dependents go on. | `packages/agent-factory/src/wave-graph/upstreams.ts:52` |
| [`isWaveId`](#interface-isWaveId) | function | ×2 | ×8 |  | `packages/agent-factory/src/wave-graph/upstreams.ts:27-29` |
| [`UpstreamWave`](#interface-UpstreamWave) | type | ×1 | ×1 | What the rules read of an upstream's wave. | `packages/agent-factory/src/wave-graph/upstreams.ts:13` |
| [`standsStill`](#interface-standsStill) | constant | ×1 | ×3 | Whether the upstream goes on only once someone acts. | `packages/agent-factory/src/wave-graph/upstreams.ts:55` |

<a id="interface-upstreamsHolding"></a>

**`upstreamsHolding`** · `packages/agent-factory/src/wave-graph/upstreams.ts:41-44` · function · ×11 files · ×17 uses

```ts
export function upstreamsHolding<Wave extends UpstreamWave>(step: LinkStep, upstreams: readonly Upstream<Wave>[]): Upstream<Wave>[]
```

The upstreams that still hold back `step`; empty: it may go on.

<a id="interface-servesGoals"></a>

**`servesGoals`** · `packages/agent-factory/src/wave-graph/upstreams.ts:32` · constant · ×8 files · ×15 uses

```ts
export const servesGoals
```

Whether the wave's upstreams follow from its goals' links; any other wave names them in `after`.

<a id="interface-upstreamText"></a>

**`upstreamText`** · `packages/agent-factory/src/wave-graph/upstreams.ts:61-70` · function · ×5 files · ×8 uses

```ts
export function upstreamText({ link, wave, planName, state }: Upstream): string
```

How a person reads the upstream: its wave's tag, or the goal without one, its plan, and why it cannot go on by itself.

<a id="interface-currentWave"></a>

**`currentWave`** · `packages/agent-factory/src/wave-graph/upstreams.ts:35-38` · function · ×4 files · ×5 uses

```ts
export function currentWave<Wave extends ServingWave & { stage: WaveStage }>(goalId: string, waves: readonly Wave[]): Wave | undefined
```

The current wave of a goal among `waves`, oldest first: the newest that serves it and is not cancelled, else the newest cancelled one.

<a id="interface-Upstream"></a>

**`Upstream`** · `packages/agent-factory/src/wave-graph/upstreams.ts:15-20` · type · ×3 files · ×13 uses

```ts
export type Upstream<Wave extends UpstreamWave = UpstreamWave>
```

<a id="interface-distinctUpstreams"></a>

**`distinctUpstreams`** · `packages/agent-factory/src/wave-graph/upstreams.ts:47-49` · function · ×2 files · ×2 uses

```ts
export function distinctUpstreams<Wave extends UpstreamWave>(upstreams: readonly Upstream<Wave>[]): Upstream<Wave>[]
```

One entry per upstream, however many goals link to it.

<a id="interface-isLost"></a>

**`isLost`** · `packages/agent-factory/src/wave-graph/upstreams.ts:52` · constant · ×2 files · ×2 uses

```ts
export const isLost
```

Whether the upstream was cancelled or deleted: nothing the factory does lets its dependents go on.

<a id="interface-isWaveId"></a>

**`isWaveId`** · `packages/agent-factory/src/wave-graph/upstreams.ts:27-29` · function · ×2 files · ×8 uses

```ts
export function isWaveId(id: string): boolean
```

<a id="interface-UpstreamWave"></a>

**`UpstreamWave`** · `packages/agent-factory/src/wave-graph/upstreams.ts:13` · type · ×1 files · ×1 uses

```ts
export type UpstreamWave
```

What the rules read of an upstream's wave.

<a id="interface-standsStill"></a>

**`standsStill`** · `packages/agent-factory/src/wave-graph/upstreams.ts:55` · constant · ×1 files · ×3 uses

```ts
export const standsStill
```

Whether the upstream goes on only once someone acts.
