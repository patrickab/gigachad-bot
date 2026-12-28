# `src/c4/ops/context.ts`

Shared toolkit of the diagram edit planners: finds elements and builds text edits that fit the source's layout.

Planners decide what to change; this gives them the parsed workspace, lookups that fail with a message for the user, and builders that insert into or remove from `{ }` blocks with matching indentation. It keeps hand-written source formatting intact.

Consumes:
- A parsed workspace and the name of the file the UI window edits

Provides:
- Lookups that throw a user-facing error for a missing element or connection
- Insertion as last child of an element or block, creating the body or `model` block when missing

Invariants:
- Edits hold offsets into the workspace's current text and are void once another edit is applied

Facts:
- An element added or moved to the top level goes into the window's file, and is refused without one; a new system gets a file of its own instead
- Model lines are added to a file's first `model` block when it has several
- Langium's own index argument does not select among repeated property values, so the helper picks from the full list

## Directory

- [`src/c4/ops/`](../ops.md)

## Imports

- [`src/c4/ast.ts`](../ast.ts.md)
- [`src/c4/fqn.ts`](../fqn.ts.md)
- [`src/c4/layout.ts`](../layout.ts.md)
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
| [`PlanContext`](#interface-PlanContext) | class | ×7 | ×31 |  | `src/c4/ops/context.ts:20-116` |
| [`cst`](#interface-cst) | constant | ×4 | ×24 |  | `src/c4/ops/context.ts:11-14` |
| [`propertyNode`](#interface-propertyNode) | constant | ×1 | ×4 | findNodeForProperty's index does not select among repeated values, so pick from the full list. | `src/c4/ops/context.ts:17-18` |

<a id="interface-PlanContext"></a>

**`PlanContext`** · `src/c4/ops/context.ts:20-116` · class · ×7 files · ×31 uses

```ts
export class PlanContext
```

<a id="interface-cst"></a>

**`cst`** · `src/c4/ops/context.ts:11-14` · constant · ×4 files · ×24 uses

```ts
export const cst
```

<a id="interface-propertyNode"></a>

**`propertyNode`** · `src/c4/ops/context.ts:17-18` · constant · ×1 files · ×4 uses

```ts
export const propertyNode
```

findNodeForProperty's index does not select among repeated values, so pick from the full list.
