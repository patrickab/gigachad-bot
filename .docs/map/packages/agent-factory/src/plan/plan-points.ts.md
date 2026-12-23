# `packages/agent-factory/src/plan/plan-points.ts`

A plan's list of points: brainstorm `point` records whose `from` is the plan record and whose wave is of the plan…

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](brainstorm.ts.md)
- [`packages/agent-factory/src/plan/feedback.ts`](feedback.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](../wave/wave-tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-plans.ts`](../actions/actions-plans.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/views/plan-card.ts`](../views/plan-card.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](../wave/wave-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Point`](#interface-Point) | interface | ×2 | ×3 | Something a reviewer or coder noted, as a plan's list keeps it. | `packages/agent-factory/src/plan/plan-points.ts:25-41` |
| [`planPoints`](#interface-planPoints) | function | ×2 | ×3 | The plan's list: every point of its waves but the dropped ones, oldest first. | `packages/agent-factory/src/plan/plan-points.ts:122-126` |
| [`closePoints`](#interface-closePoints) | function | ×1 | ×1 |  | `packages/agent-factory/src/plan/plan-points.ts:256-265` |
| [`closingMinorsTask`](#interface-closingMinorsTask) | function | ×1 | ×1 | The closing minors task of `fold`, its plan's last wave about to merge (contract minors-carry): every open minor point… | `packages/agent-factory/src/plan/plan-points.ts:237-251` |
| [`recordWavePoints`](#interface-recordWavePoints) | function | ×1 | ×1 | Appends the wave's points to its plan's list, settles the points its done minors tasks were given and carries its open… | `packages/agent-factory/src/plan/plan-points.ts:217-228` |
| [`ClosedPoints`](#interface-ClosedPoints) | type | ×0 | ×0 | What `points.close` answers: the points as they were before, and the list's open count after. | `packages/agent-factory/src/plan/plan-points.ts:254` |
| [`appendPoints`](#interface-appendPoints) | function | ×0 | ×0 |  | `packages/agent-factory/src/plan/plan-points.ts:109-119` |
| [`pointId`](#interface-pointId) | function | ×0 | ×0 |  | `packages/agent-factory/src/plan/plan-points.ts:47-50` |
| [`wavePoints`](#interface-wavePoints) | function | ×0 | ×0 | The wave's points from its view and log (rules: contract `points-1-open-points`). | `packages/agent-factory/src/plan/plan-points.ts:57-78` |

<a id="interface-Point"></a>

**`Point`** · `packages/agent-factory/src/plan/plan-points.ts:25-41` · interface · ×2 files · ×3 uses

```ts
export interface Point
```

Something a reviewer or coder noted, as a plan's list keeps it.

<a id="interface-planPoints"></a>

**`planPoints`** · `packages/agent-factory/src/plan/plan-points.ts:122-126` · function · ×2 files · ×3 uses

```ts
export async function planPoints(store: string): Promise<Point[]>
```

The plan's list: every point of its waves but the dropped ones, oldest first.

<a id="interface-closePoints"></a>

**`closePoints`** · `packages/agent-factory/src/plan/plan-points.ts:256-265` · function · ×1 files · ×1 uses

```ts
export async function closePoints(store: string, pointIds: readonly string[], dropped: boolean): Promise<ClosedPoints>
```

<a id="interface-closingMinorsTask"></a>

**`closingMinorsTask`** · `packages/agent-factory/src/plan/plan-points.ts:237-251` · function · ×1 files · ×1 uses

```ts
export async function closingMinorsTask(fold: WaveFold, pending: readonly NewWaveEvent[]): Promise<{ key: string; events: NewWaveEvent[] } | null>
```

The closing minors task of `fold`, its plan's last wave about to merge (contract minors-carry): every open minor
point of the store without a why and the wave's own minor findings so far, but those given to a done minors task of
the wave. Null without a plan record, with `fixMinors` off, while another wave of the store is not final, or with no
point left. `pending`: the events the stage choice will append, not yet in the log; the minor findings of a `review`
among them count as the wave's own. The caller checks that the wave has no closing task yet (`hasClosingMinorsTask`).

<a id="interface-recordWavePoints"></a>

**`recordWavePoints`** · `packages/agent-factory/src/plan/plan-points.ts:217-228` · function · ×1 files · ×1 uses

```ts
export async function recordWavePoints(view: WaveView, events: readonly WaveEvent[]): Promise<PointsSummary>
```

Appends the wave's points to its plan's list, settles the points its done minors tasks were given and carries its
open minor points on; answers the counts after settling. For a wave with a plan only.

<a id="interface-ClosedPoints"></a>

**`ClosedPoints`** · `packages/agent-factory/src/plan/plan-points.ts:254` · type · ×0 files · ×0 uses

```ts
export type ClosedPoints
```

What `points.close` answers: the points as they were before, and the list's open count after.

<a id="interface-appendPoints"></a>

**`appendPoints`** · `packages/agent-factory/src/plan/plan-points.ts:109-119` · function · ×0 files · ×0 uses

```ts
export async function appendPoints(store: string, points: readonly Point[]): Promise<void>
```

<a id="interface-pointId"></a>

**`pointId`** · `packages/agent-factory/src/plan/plan-points.ts:47-50` · function · ×0 files · ×0 uses

```ts
export function pointId(waveId: string, point: PointContent): string
```

<a id="interface-wavePoints"></a>

**`wavePoints`** · `packages/agent-factory/src/plan/plan-points.ts:57-78` · function · ×0 files · ×0 uses

```ts
export function wavePoints(view: WaveView, events: readonly WaveEvent[]): Point[]
```

The wave's points from its view and log (rules: contract `points-1-open-points`).
