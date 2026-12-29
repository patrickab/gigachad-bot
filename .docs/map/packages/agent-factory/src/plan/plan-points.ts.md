# `packages/agent-factory/src/plan/plan-points.ts`

Keeps a plan's list of open review remarks and hands the minor findings to tasks that fix them.

Reviewers and coders note things nobody acts on at once: minor findings, risks, contract changes, handovers. When a wave merges, they go on its plan's list; open minor findings become a small extra task in a later wave of the plan or, for its last wave, a closing task, so that they are fixed before the plan lands.

Consumes:
- A merged wave's findings, notes and log events
- The session of a done fix task, for what its coder answered per point in `findings` of `coder_done`
- The repository's `fixMinors` setting, which turns the fix tasks on or off
- Brainstorm `point` records linked to the plan record

Provides:
- The plan's points for reports and `points.close`, which refuses unknown or dropped ids
- Counts of fixed, left and still open points after a wave merges
- The closing task for the plan's last wave; null while another wave of the store is not final
- For the review export: the id a medium finding has on the list, and the state and why of every point by id, dropped ones included

Invariants:
- A point's id is computed from its content: the same point is stored once, and a dropped one never returns
- A done fix task settles the points it was given: one answered `fixed` closes, any other stays open, with the reason of its answer or of a `left` note as its why
- After a merge the points are stored first, then settled, then carried on, so what the wave fixed is not carried
- A merged wave's minors are carried at most once: a wave that already holds its minors task blocks a second one

State:
- Point records in the repository's brainstorm; dropped ones stay there and are hidden from the list

Facts:
- A point the coder does not answer stays open without a why and counts as left; an earlier wave's point is not carried again, so only the closing task can still take it up
- The carried task goes to the first wave of the store that has not begun its review and waits until that wave's branch holds the target's tip; without such a wave the points stay open
- A failed poke of that wave's runner is noted to the supervisor and only delays the task
- The closing task leaves out the points that done fix tasks of its own wave answered, and takes those they were given but did not answer
- A point given to two done fix tasks of a wave settles once, by the last answer
- A fix task whose record is gone has no answers: its points stay open, with a why only from `left` notes
- Changing what goes into the id calculation makes known points appear as new ones
- The closing task asks for a review of its own, because no final review follows it
- The caller checks that the wave has no closing task yet; without that check a second one is still not made, because its key is taken

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/config.ts`](../base/config.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](plan-store.ts.md)
- [`packages/agent-factory/src/task/findings.ts`](../task/findings.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-tasks.ts`](../wave/wave-tasks.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-plans.ts`](../actions/actions-plans.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/stats/reviews-export.ts`](../stats/reviews-export.ts.md)
- [`packages/agent-factory/src/views/plan-card.ts`](../views/plan-card.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](../wave/wave-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Point`](#interface-Point) | interface | ×2 | ×4 | Something a reviewer or coder noted, as a plan's list keeps it. | `packages/agent-factory/src/plan/plan-points.ts:34-50` |
| [`planPoints`](#interface-planPoints) | function | ×2 | ×2 | The plan's list: every point of its waves but the dropped ones, oldest first. | `packages/agent-factory/src/plan/plan-points.ts:136-140` |
| [`PointOutcome`](#interface-PointOutcome) | type | ×1 | ×3 | What became of a point: its state on the plan's list and why the plan's minors task left it. | `packages/agent-factory/src/plan/plan-points.ts:143` |
| [`closePoints`](#interface-closePoints) | function | ×1 | ×1 |  | `packages/agent-factory/src/plan/plan-points.ts:303-312` |
| [`closingMinorsTask`](#interface-closingMinorsTask) | function | ×1 | ×1 | The closing minors task of `fold`, its plan's last wave about to merge (contract minors-carry): every open minor point… | `packages/agent-factory/src/plan/plan-points.ts:283-298` |
| [`findingPointId`](#interface-findingPointId) | function | ×1 | ×1 | The id the medium `finding` has on the plan's list; `task`: the key of the task its review judged, null: the wave's own… | `packages/agent-factory/src/plan/plan-points.ts:66-68` |
| [`pointOutcomes`](#interface-pointOutcomes) | function | ×1 | ×1 | Every point ever on the plan's list by its id, dropped ones included. | `packages/agent-factory/src/plan/plan-points.ts:146-149` |
| [`recordWavePoints`](#interface-recordWavePoints) | function | ×1 | ×1 | Appends the wave's points to its plan's list, settles the points its done minors tasks were given and carries its open… | `packages/agent-factory/src/plan/plan-points.ts:263-274` |
| [`ClosedPoints`](#interface-ClosedPoints) | type | ×0 | ×0 | What `points.close` answers: the points as they were before, and the list's open count after. | `packages/agent-factory/src/plan/plan-points.ts:301` |
| [`appendPoints`](#interface-appendPoints) | function | ×0 | ×0 |  | `packages/agent-factory/src/plan/plan-points.ts:123-133` |
| [`pointId`](#interface-pointId) | function | ×0 | ×0 |  | `packages/agent-factory/src/plan/plan-points.ts:56-59` |
| [`wavePoints`](#interface-wavePoints) | function | ×0 | ×0 | The wave's points from its view and log (rules: contract `points-1-open-points`). | `packages/agent-factory/src/plan/plan-points.ts:71-92` |

<a id="interface-Point"></a>

**`Point`** · `packages/agent-factory/src/plan/plan-points.ts:34-50` · interface · ×2 files · ×4 uses

```ts
export interface Point
```

Something a reviewer or coder noted, as a plan's list keeps it.

<a id="interface-planPoints"></a>

**`planPoints`** · `packages/agent-factory/src/plan/plan-points.ts:136-140` · function · ×2 files · ×2 uses

```ts
export async function planPoints(store: string): Promise<Point[]>
```

The plan's list: every point of its waves but the dropped ones, oldest first.

<a id="interface-PointOutcome"></a>

**`PointOutcome`** · `packages/agent-factory/src/plan/plan-points.ts:143` · type · ×1 files · ×3 uses

```ts
export type PointOutcome
```

What became of a point: its state on the plan's list and why the plan's minors task left it.

<a id="interface-closePoints"></a>

**`closePoints`** · `packages/agent-factory/src/plan/plan-points.ts:303-312` · function · ×1 files · ×1 uses

```ts
export async function closePoints(store: string, pointIds: readonly string[], dropped: boolean): Promise<ClosedPoints>
```

<a id="interface-closingMinorsTask"></a>

**`closingMinorsTask`** · `packages/agent-factory/src/plan/plan-points.ts:283-298` · function · ×1 files · ×1 uses

```ts
export async function closingMinorsTask(fold: WaveFold, pending: readonly NewWaveEvent[]): Promise<{ key: string; events: NewWaveEvent[] } | null>
```

The closing minors task of `fold`, its plan's last wave about to merge (contract minors-carry): every open minor
point of the store without a why and the wave's own medium findings so far, but those a done minors task of the wave
answered. Null without a plan record, with `fixMinors` off, while another wave of the store is not final, or with no
point left. `pending`: the events the stage choice will append, not yet in the log; the medium findings of a `review`
among them count as the wave's own. The caller checks that the wave has no closing task yet (`hasClosingMinorsTask`).

<a id="interface-findingPointId"></a>

**`findingPointId`** · `packages/agent-factory/src/plan/plan-points.ts:66-68` · function · ×1 files · ×1 uses

```ts
export function findingPointId(waveId: string, task: string | null, finding: Finding): string
```

The id the medium `finding` has on the plan's list; `task`: the key of the task its review judged, null: the wave's own review.

<a id="interface-pointOutcomes"></a>

**`pointOutcomes`** · `packages/agent-factory/src/plan/plan-points.ts:146-149` · function · ×1 files · ×1 uses

```ts
export async function pointOutcomes(store: string): Promise<Map<string, PointOutcome>>
```

Every point ever on the plan's list by its id, dropped ones included.

<a id="interface-recordWavePoints"></a>

**`recordWavePoints`** · `packages/agent-factory/src/plan/plan-points.ts:263-274` · function · ×1 files · ×1 uses

```ts
export async function recordWavePoints(view: WaveView, events: readonly WaveEvent[]): Promise<PointsSummary>
```

Appends the wave's points to its plan's list, settles the points its done minors tasks were given and carries its
open minor points on; answers the counts after settling. For a wave with a plan only.

<a id="interface-ClosedPoints"></a>

**`ClosedPoints`** · `packages/agent-factory/src/plan/plan-points.ts:301` · type · ×0 files · ×0 uses

```ts
export type ClosedPoints
```

What `points.close` answers: the points as they were before, and the list's open count after.

<a id="interface-appendPoints"></a>

**`appendPoints`** · `packages/agent-factory/src/plan/plan-points.ts:123-133` · function · ×0 files · ×0 uses

```ts
export async function appendPoints(store: string, points: readonly Point[]): Promise<void>
```

<a id="interface-pointId"></a>

**`pointId`** · `packages/agent-factory/src/plan/plan-points.ts:56-59` · function · ×0 files · ×0 uses

```ts
export function pointId(waveId: string, point: PointContent): string
```

<a id="interface-wavePoints"></a>

**`wavePoints`** · `packages/agent-factory/src/plan/plan-points.ts:71-92` · function · ×0 files · ×0 uses

```ts
export function wavePoints(view: WaveView, events: readonly WaveEvent[]): Point[]
```

The wave's points from its view and log (rules: contract `points-1-open-points`).
