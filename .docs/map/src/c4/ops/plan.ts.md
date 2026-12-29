# `src/c4/ops/plan.ts`

Routes each requested diagram edit to the planner that works out its source and position changes.

Consumes:
- Operations whose name the caller has checked: `plan` itself does not check it

Provides:
- One plan per operation: text edits, renames, position changes and what was created
- The test for whether a value names a known operation, which the server applies to each request entry

Invariants:
- The table's type demands a planner for every operation, so a new operation without one does not compile

Facts:
- Arranging nodes changes saved positions only and never the source text
- Arranging a view whose layout file is unreadable is refused with a message asking to repair or delete the file
- The name test uses own properties of the table, so inherited names like `toString` are refused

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
- [`src/c4/wire.ts`](../wire.ts.md)

## Imported by

- [`src/c4/ops/apply.ts`](apply.ts.md)
- [`src/c4/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isOperationName`](#interface-isOperationName) | constant | ×1 | ×1 |  | `src/c4/ops/plan.ts:40` |
| [`plan`](#interface-plan) | function | ×1 | ×1 |  | `src/c4/ops/plan.ts:42-45` |

<a id="interface-isOperationName"></a>

**`isOperationName`** · `src/c4/ops/plan.ts:40` · constant · ×1 files · ×1 uses

```ts
export const isOperationName
```

<a id="interface-plan"></a>

**`plan`** · `src/c4/ops/plan.ts:42-45` · function · ×1 files · ×1 uses

```ts
export async function plan(c: PlanContext, op: Operation): Promise<Plan>
```
