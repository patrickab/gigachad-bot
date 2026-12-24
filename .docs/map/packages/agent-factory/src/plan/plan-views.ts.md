# `packages/agent-factory/src/plan/plan-views.ts`

Describes a plan's own agents, its architect and scouts, for display: status, turns, time and cost.

Some agents work for a whole plan and not for one of its waves. This read-only view puts their records and sessions together for the plan card, the plan report, the brainstorm graph and the notices to a session.

Consumes:
- The architect's turn log and whether its job runs
- The plan's agent records, which tie a turn to its session
- The sessions' transcripts for usage, context and end times

Provides:
- A plan's agents with usage, null when it has neither an architect turn nor a scout
- When each agent last left a recorded fact, by handle
- The plans whose architect a session gave a turn, and which of them owe it the architect's notice: those whose latest turn is its own

Facts:
- A turn is matched to its session by time: the launch recorded after the turn's start and before the next turn's
- A turn without an end reads as running only when it is the latest and the job lives, else as interrupted
- Time or usage is null for the whole architect as soon as it is unknown for one turn
- A session's plans are chosen by the architects' turn logs before any agent session is parsed: parsing every architect's sessions slows each notifier look

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/agents/thread-transcript.ts`](../agents/thread-transcript.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/job.ts`](../base/job.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](architect.ts.md)
- [`packages/agent-factory/src/task/task-views.ts`](../task/task-views.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/stats/plan-report.ts`](../stats/plan-report.ts.md)
- [`packages/agent-factory/src/views/brainstorm-answer.ts`](../views/brainstorm-answer.ts.md)
- [`packages/agent-factory/src/views/plan-card.ts`](../views/plan-card.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](../views/tree-input.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`planView`](#interface-planView) | function | ×3 | ×3 | The plan's agents of `store`, null when it has neither an architect turn nor a scout. | `packages/agent-factory/src/plan/plan-views.ts:16-18` |
| [`architectNoticePlans`](#interface-architectNoticePlans) | function | ×1 | ×1 | The plans whose architect's latest turn is of the Pi session `origin`. | `packages/agent-factory/src/plan/plan-views.ts:94-96` |
| [`planLook`](#interface-planLook) | function | ×1 | ×1 | `planView` and the time of the last fact its records hold of each agent's run, by handle: the architect's last ended… | `packages/agent-factory/src/plan/plan-views.ts:24-37` |
| [`sessionPlanViews`](#interface-sessionPlanViews) | function | ×1 | ×1 | The plans whose architect had a turn of the Pi session `origin`. | `packages/agent-factory/src/plan/plan-views.ts:99-101` |
| [`planViews`](#interface-planViews) | function | ×0 | ×0 | Every plan with an architect turn. | `packages/agent-factory/src/plan/plan-views.ts:89-91` |

<a id="interface-planView"></a>

**`planView`** · `packages/agent-factory/src/plan/plan-views.ts:16-18` · function · ×3 files · ×3 uses

```ts
export async function planView(store: string): Promise<PlanView | null>
```

The plan's agents of `store`, null when it has neither an architect turn nor a scout.

<a id="interface-architectNoticePlans"></a>

**`architectNoticePlans`** · `packages/agent-factory/src/plan/plan-views.ts:94-96` · function · ×1 files · ×1 uses

```ts
export async function architectNoticePlans(origin: string): Promise<PlanView[]>
```

The plans whose architect's latest turn is of the Pi session `origin`.

<a id="interface-planLook"></a>

**`planLook`** · `packages/agent-factory/src/plan/plan-views.ts:24-37` · function · ×1 files · ×1 uses

```ts
export async function planLook(store: string): Promise<{ view: PlanView; lastFacts: Map<string, string> } | null>
```

`planView` and the time of the last fact its records hold of each agent's run, by handle: the architect's last ended
turn, each scout's end; an agent without one is absent.

<a id="interface-sessionPlanViews"></a>

**`sessionPlanViews`** · `packages/agent-factory/src/plan/plan-views.ts:99-101` · function · ×1 files · ×1 uses

```ts
export async function sessionPlanViews(origin: string): Promise<PlanView[]>
```

The plans whose architect had a turn of the Pi session `origin`.

<a id="interface-planViews"></a>

**`planViews`** · `packages/agent-factory/src/plan/plan-views.ts:89-91` · function · ×0 files · ×0 uses

```ts
export async function planViews(): Promise<PlanView[]>
```

Every plan with an architect turn.
