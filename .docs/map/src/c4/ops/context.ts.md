# `src/c4/ops/context.ts`

What every planner works against: the parsed workspace, the window's file, and the syntax-tree-aware edit builders they…

## Directory

- [`src/c4/ops/`](../ops.md)

## Imports

- [`src/c4/ast.ts`](../ast.ts.md)
- [`src/c4/fqn.ts`](../fqn.ts.md)
- [`src/c4/ops/operation.ts`](operation.ts.md)
- [`src/c4/ops/text.ts`](text.ts.md)
- [`src/c4/workspace.ts`](../workspace.ts.md)

## Imported by

- [`src/c4/ops/apply.ts`](apply.ts.md)
- [`src/c4/ops/plan-delete.ts`](plan-delete.ts.md)
- [`src/c4/ops/plan-elements.ts`](plan-elements.ts.md)
- [`src/c4/ops/plan-files.ts`](plan-files.ts.md)
- [`src/c4/ops/plan-move.ts`](plan-move.ts.md)
- [`src/c4/ops/plan-views.ts`](plan-views.ts.md)
- [`src/c4/ops/plan.ts`](plan.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlanContext`](#interface-PlanContext) | class | ×7 | ×30 |  | `src/c4/ops/context.ts:19-109` |
| [`cst`](#interface-cst) | constant | ×4 | ×22 |  | `src/c4/ops/context.ts:10-13` |
| [`propertyNode`](#interface-propertyNode) | constant | ×1 | ×6 | findNodeForProperty's index does not select among repeated values, so pick from the full list. | `src/c4/ops/context.ts:16-17` |

<a id="interface-PlanContext"></a>

**`PlanContext`** · `src/c4/ops/context.ts:19-109` · class · ×7 files · ×30 uses

```ts
export class PlanContext
```

<a id="interface-cst"></a>

**`cst`** · `src/c4/ops/context.ts:10-13` · constant · ×4 files · ×22 uses

```ts
export const cst
```

<a id="interface-propertyNode"></a>

**`propertyNode`** · `src/c4/ops/context.ts:16-17` · constant · ×1 files · ×6 uses

```ts
export const propertyNode
```

findNodeForProperty's index does not select among repeated values, so pick from the full list.
