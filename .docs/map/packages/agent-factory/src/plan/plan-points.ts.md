# `packages/agent-factory/src/plan/plan-points.ts`

A plan's list of points: brainstorm `point` records whose `from` is the plan record and whose wave is of the plan…

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](brainstorm.ts.md)
- [`packages/agent-factory/src/plan/feedback.ts`](feedback.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-plans.ts`](../actions/actions-plans.ts.md)
- [`packages/agent-factory/src/plan/plan-stage.ts`](plan-stage.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/views/plan-card.ts`](../views/plan-card.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](../wave/wave-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Point`](#interface-Point) | interface | ×2 | ×3 | Something a reviewer or coder noted, as a plan's list keeps it. | `packages/agent-factory/src/plan/plan-points.ts:18-34` |
| [`planPoints`](#interface-planPoints) | function | ×2 | ×3 | The plan's list: every point of its waves but the dropped ones, oldest first. | `packages/agent-factory/src/plan/plan-points.ts:117-121` |
| [`MINORS_TASK`](#interface-MINORS_TASK) | constant | ×1 | ×1 | The key of the task of a plan's minors wave that fixes the plan's minor findings. | `packages/agent-factory/src/plan/plan-points.ts:39` |
| [`closePoints`](#interface-closePoints) | function | ×1 | ×1 |  | `packages/agent-factory/src/plan/plan-points.ts:169-178` |
| [`openMinorPoints`](#interface-openMinorPoints) | function | ×1 | ×1 | The plan's open minor findings, the ones its minors wave is given. | `packages/agent-factory/src/plan/plan-points.ts:134-136` |
| [`recordWavePoints`](#interface-recordWavePoints) | function | ×1 | ×1 | Appends the wave's points to its plan's list and settles the points its minors task was given; for a wave with a plan… | `packages/agent-factory/src/plan/plan-points.ts:157-164` |
| [`ClosedPoints`](#interface-ClosedPoints) | type | ×0 | ×0 | What `points.close` answers: the points as they were before, and the list's open count after. | `packages/agent-factory/src/plan/plan-points.ts:167` |
| [`appendPoints`](#interface-appendPoints) | function | ×0 | ×0 |  | `packages/agent-factory/src/plan/plan-points.ts:104-114` |
| [`pointId`](#interface-pointId) | function | ×0 | ×0 |  | `packages/agent-factory/src/plan/plan-points.ts:42-45` |
| [`wavePoints`](#interface-wavePoints) | function | ×0 | ×0 | The wave's points from its view and log (rules: contract `points-1-open-points`). | `packages/agent-factory/src/plan/plan-points.ts:52-73` |

<a id="interface-Point"></a>

**`Point`** · `packages/agent-factory/src/plan/plan-points.ts:18-34` · interface · ×2 files · ×3 uses

```ts
export interface Point
```

Something a reviewer or coder noted, as a plan's list keeps it.

<a id="interface-planPoints"></a>

**`planPoints`** · `packages/agent-factory/src/plan/plan-points.ts:117-121` · function · ×2 files · ×3 uses

```ts
export async function planPoints(store: string): Promise<Point[]>
```

The plan's list: every point of its waves but the dropped ones, oldest first.

<a id="interface-MINORS_TASK"></a>

**`MINORS_TASK`** · `packages/agent-factory/src/plan/plan-points.ts:39` · constant · ×1 files · ×1 uses

```ts
export const MINORS_TASK
```

The key of the task of a plan's minors wave that fixes the plan's minor findings.

<a id="interface-closePoints"></a>

**`closePoints`** · `packages/agent-factory/src/plan/plan-points.ts:169-178` · function · ×1 files · ×1 uses

```ts
export async function closePoints(store: string, pointIds: readonly string[], dropped: boolean): Promise<ClosedPoints>
```

<a id="interface-openMinorPoints"></a>

**`openMinorPoints`** · `packages/agent-factory/src/plan/plan-points.ts:134-136` · function · ×1 files · ×1 uses

```ts
export async function openMinorPoints(store: string): Promise<Point[]>
```

The plan's open minor findings, the ones its minors wave is given.

<a id="interface-recordWavePoints"></a>

**`recordWavePoints`** · `packages/agent-factory/src/plan/plan-points.ts:157-164` · function · ×1 files · ×1 uses

```ts
export async function recordWavePoints(view: WaveView, events: readonly WaveEvent[]): Promise<PointsSummary>
```

Appends the wave's points to its plan's list and settles the points its minors task was given; for a wave with a plan only.

<a id="interface-ClosedPoints"></a>

**`ClosedPoints`** · `packages/agent-factory/src/plan/plan-points.ts:167` · type · ×0 files · ×0 uses

```ts
export type ClosedPoints
```

What `points.close` answers: the points as they were before, and the list's open count after.

<a id="interface-appendPoints"></a>

**`appendPoints`** · `packages/agent-factory/src/plan/plan-points.ts:104-114` · function · ×0 files · ×0 uses

```ts
export async function appendPoints(store: string, points: readonly Point[]): Promise<void>
```

<a id="interface-pointId"></a>

**`pointId`** · `packages/agent-factory/src/plan/plan-points.ts:42-45` · function · ×0 files · ×0 uses

```ts
export function pointId(waveId: string, point: PointContent): string
```

<a id="interface-wavePoints"></a>

**`wavePoints`** · `packages/agent-factory/src/plan/plan-points.ts:52-73` · function · ×0 files · ×0 uses

```ts
export function wavePoints(view: WaveView, events: readonly WaveEvent[]): Point[]
```

The wave's points from its view and log (rules: contract `points-1-open-points`).
