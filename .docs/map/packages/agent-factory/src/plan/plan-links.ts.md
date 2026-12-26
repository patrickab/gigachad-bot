# `packages/agent-factory/src/plan/plan-links.ts`

Turns links between plans, written before links named goals, into links between the plans' goals.

Plans queued behind one another by the older plan links keep their order when plans no longer wait as a whole: before any start, the first goals of the waiting plan get links to the last goals of the plan it waited for. What cannot be turned is told to the supervisor once the plan has a first wave, and then dropped.

Consumes:
- The `after` lines of plan records that have not started: `<plan record id>` or `<plan record id>: <reason>`
- The pure rules of links between goals, which also judge whether the new links may stand
- Whether the other plan ever landed (`plan-standing.ts`)

Provides:
- Links of goals in place of plan links; a link to a landed plan is dropped as fulfilled, also when told of a started plan's lines
- One note on the plan's first wave that names each dropped link to a plan that has not landed, and why; none when all are fulfilled

Invariants:
- The caller of the turning holds the plan records lock
- The goals' links are written before the plan's `after` is emptied; a repeated run adds no link a goal already has and writes nothing then
- New links are added to what `goalLinksOf` reads, never to the bare field, or an older goal loses the links its `from` implies

State:
- A line that could not be turned stays in the plan's `after`, also past the start, until it is told

Facts:
- A plan started by an earlier release keeps its old lines until a first wave of it is declared: one that already has waves keeps them unread
- A line stays when the other plan was deleted, when either plan has no goal, or when the new links would close a loop
- Malformed stored lines throw and stop the start

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](plan-standing.ts.md)
- [`packages/agent-factory/src/wave-graph/goal-links.ts`](../wave-graph/goal-links.ts.md)
- [`packages/agent-factory/src/wave-graph/links-of-plans.ts`](../wave-graph/links-of-plans.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/plan-approval.ts`](plan-approval.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`tellDroppedPlanLinks`](#interface-tellDroppedPlanLinks) | function | ×1 | ×1 | Tells the supervisor on `waveId`, the first wave of the started plan `planId`, which plan links were dropped, and… | `packages/agent-factory/src/plan/plan-links.ts:54-61` |
| [`turnPlanLinks`](#interface-turnPlanLinks) | function | ×1 | ×1 | Turns the plan links of every plan that has not started into links of its goals; what cannot be turned stays. | `packages/agent-factory/src/plan/plan-links.ts:33-48` |

<a id="interface-tellDroppedPlanLinks"></a>

**`tellDroppedPlanLinks`** · `packages/agent-factory/src/plan/plan-links.ts:54-61` · function · ×1 files · ×1 uses

```ts
export async function tellDroppedPlanLinks(brainstorm: Brainstorm, planId: string, waveId: string): Promise<void>
```

Tells the supervisor on `waveId`, the first wave of the started plan `planId`, which plan links were dropped, and empties
them. A link to a landed plan is fulfilled: it goes without a word.

<a id="interface-turnPlanLinks"></a>

**`turnPlanLinks`** · `packages/agent-factory/src/plan/plan-links.ts:33-48` · function · ×1 files · ×1 uses

```ts
export async function turnPlanLinks(brainstorm: Brainstorm): Promise<void>
```

Turns the plan links of every plan that has not started into links of its goals; what cannot be turned stays.
