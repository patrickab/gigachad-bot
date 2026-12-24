# `packages/agent-factory/src/plan/plan-links.ts`

Reads and checks the links by which one plan waits for others to land before it starts

A plan's record can name other plans it must wait for, each with an optional reason. This file defines how such a link is written and refuses links that could never be fulfilled, before they are stored.

Consumes:
- The `after` lines of a plan record: `<plan record id>` or `<plan record id>: <reason>`

Provides:
- The links of a stored plan record, in stored order
- The refusal of a malformed link, one to the plan itself, a repeated one, one to no live plan, and a loop of waiting plans, which it names

Invariants:
- Links form no loop: judging a plan's standing walks along them and relies on it
- Imports nothing of the brainstorm or plan store code, because the brainstorm checks each written link here

Facts:
- A stored link can still name a plan deleted later; only a newly written list must name live plans
- Reading a stored link that is malformed throws as well

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/brainstorm.ts`](brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-due.ts`](plan-due.ts.md)
- [`packages/agent-factory/src/plan/plan-standing.ts`](plan-standing.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`planLinksOf`](#interface-planLinksOf) | function | ×2 | ×2 | The links of a stored plan record, in stored order; none for a record without `after`. | `packages/agent-factory/src/plan/plan-links.ts:21-23` |
| [`PlanLink`](#interface-PlanLink) | type | ×1 | ×1 | One plan another waits for; `reason` null when none was given. | `packages/agent-factory/src/plan/plan-links.ts:10` |
| [`requirePlanLinks`](#interface-requirePlanLinks) | function | ×1 | ×1 | Refuses the lines `after` written to the plan `planId`, over the brainstorm's live `plans` as they are before the write. | `packages/agent-factory/src/plan/plan-links.ts:42-56` |

<a id="interface-planLinksOf"></a>

**`planLinksOf`** · `packages/agent-factory/src/plan/plan-links.ts:21-23` · function · ×2 files · ×2 uses

```ts
export function planLinksOf(item: Item): PlanLink[]
```

The links of a stored plan record, in stored order; none for a record without `after`.

<a id="interface-PlanLink"></a>

**`PlanLink`** · `packages/agent-factory/src/plan/plan-links.ts:10` · type · ×1 files · ×1 uses

```ts
export type PlanLink
```

One plan another waits for; `reason` null when none was given.

<a id="interface-requirePlanLinks"></a>

**`requirePlanLinks`** · `packages/agent-factory/src/plan/plan-links.ts:42-56` · function · ×1 files · ×1 uses

```ts
export function requirePlanLinks(planId: string, after: readonly string[], plans: readonly Item[]): void
```

Refuses the lines `after` written to the plan `planId`, over the brainstorm's live `plans` as they are before the write.
