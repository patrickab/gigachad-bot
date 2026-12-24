# `packages/agent-factory/src/plan/plan-links.ts`

The links between plans: how a plan record's `after` names the plans it waits for, and which written `after` is refused…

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
