# `packages/agent-factory/src/notify/architect-report.ts`

Tells the supervisor of each other plan whose goals' links an architect's turn changed what changed there, why and how…

## Directory

- [`packages/agent-factory/src/notify/`](../notify.md)

## Imports

- [`packages/agent-factory/src/agents/message-client.ts`](../agents/message-client.ts.md)
- [`packages/agent-factory/src/agents/messages.ts`](../agents/messages.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-supervisors.ts`](../plan/plan-supervisors.ts.md)
- [`packages/agent-factory/src/wave-graph/goal-links.ts`](../wave-graph/goal-links.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/architect-runner.ts`](../plan/architect-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`reportArchitectChanges`](#interface-reportArchitectChanges) | function | ×1 | ×1 | Tells each supervisor of the other plans the turn changed what changed there and why; none changed: tells nobody.… | `packages/agent-factory/src/notify/architect-report.ts:138-164` |
| [`PlanTurn`](#interface-PlanTurn) | type | ×0 | ×0 | `repo`: the brainstorm's; `plan`: the id of the architect's plan record. | `packages/agent-factory/src/notify/architect-report.ts:23` |

<a id="interface-reportArchitectChanges"></a>

**`reportArchitectChanges`** · `packages/agent-factory/src/notify/architect-report.ts:138-164` · function · ×1 files · ×1 uses

```ts
export async function reportArchitectChanges(planTurn: PlanTurn, log: (text: string) => void): Promise<void>
```

Tells each supervisor of the other plans the turn changed what changed there and why; none changed: tells nobody. `log`: the runner's log.

<a id="interface-PlanTurn"></a>

**`PlanTurn`** · `packages/agent-factory/src/notify/architect-report.ts:23` · type · ×0 files · ×0 uses

```ts
export type PlanTurn
```

`repo`: the brainstorm's; `plan`: the id of the architect's plan record.
