# `src/c4/ops/plan-move.ts`

Planner that moves an element, rewriting every reference to it.

## Directory

- [`src/c4/ops/`](../ops.md)

## Imports

- [`src/c4/fqn.ts`](../fqn.ts.md)
- [`src/c4/ops/context.ts`](context.ts.md)
- [`src/c4/ops/operation.ts`](operation.ts.md)
- [`src/c4/ops/text.ts`](text.ts.md)

## Imported by

- [`src/c4/ops/plan.ts`](plan.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`reparent`](#interface-reparent) | function | ×1 | ×1 | Moves an element's text under `parent`, rewriting qualified references into it as absolute FQNs. | `src/c4/ops/plan-move.ts:22-63` |

<a id="interface-reparent"></a>

**`reparent`** · `src/c4/ops/plan-move.ts:22-63` · function · ×1 files · ×1 uses

```ts
export async function reparent(c: PlanContext, op: Op<'reparent'>): Promise<Plan>
```

Moves an element's text under `parent`, rewriting qualified references into it as absolute FQNs.
