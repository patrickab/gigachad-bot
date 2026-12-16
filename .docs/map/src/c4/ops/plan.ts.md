# `src/c4/ops/plan.ts`

One planner per operation: what source edits and position changes it makes.

## Directory

- [`src/c4/ops/`](../ops.md)

## Imports

- [`src/c4/ops/context.ts`](context.ts.md)
- [`src/c4/ops/operation.ts`](operation.ts.md)
- [`src/c4/ops/pins.ts`](pins.ts.md)
- [`src/c4/ops/plan-delete.ts`](plan-delete.ts.md)
- [`src/c4/ops/plan-elements.ts`](plan-elements.ts.md)
- [`src/c4/ops/plan-files.ts`](plan-files.ts.md)
- [`src/c4/ops/plan-move.ts`](plan-move.ts.md)
- [`src/c4/ops/plan-views.ts`](plan-views.ts.md)

## Imported by

- [`src/c4/ops/apply.ts`](apply.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`plan`](#interface-plan) | function | ×1 | ×1 |  | `src/c4/ops/plan.ts:33-39` |

<a id="interface-plan"></a>

**`plan`** · `src/c4/ops/plan.ts:33-39` · function · ×1 files · ×1 uses

```ts
export async function plan(c: PlanContext, op: Operation): Promise<Plan>
```
