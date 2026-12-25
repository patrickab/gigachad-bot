# `src/c4/ops/plan-delete.ts`

Plans deletions in a diagram, taking connections, scoped views, extend blocks and view entries of the element along.

A leftover reference to a deleted element would be a parse error, so connections, views scoped to it, `extend` blocks and view entries go too. The same is done after a person removed an element by hand in the text; there a name that never meant a removed element, such as a typo, stays for the caller to report.

Consumes:
- Resolved references across all source files of the workspace
- For the cleanup after a hand edit: the sources from before that edit, parsed as a workspace of their own

Provides:
- Edits deleting the selected elements and connections with those uses of the elements
- Edits dropping the connections, scoped views, `extend` blocks and view entries that name an element a hand edit removed

Invariants:
- Spans inside another removed span are dropped, so the resulting edits never overlap
- The cleanup never prunes for an unresolved tag or relationship kind

Facts:
- The cleanup takes an unresolved name as a use of a removed element when it is written as that element's full id, or when the same written name in the same file named only removed elements before the edit
- A short name first typed in the edit that removes its element is not recognised and stays as an error, as does one that also named an element still there: LikeC4's scope rules are deliberately not imitated
- An element whose id changed in the text counts as removed
- Deleting an element takes its nested elements and the same uses of them along; a reference in another place, such as a view's style rule or a dynamic view's step, stays, and the batch runner then refuses the deletion
- A view rule loses only the entries naming the element and goes entirely when none remain

## Directory

- [`src/c4/ops/`](../ops.md)

## Imports

- [`src/c4/ast.ts`](../ast.ts.md)
- [`src/c4/fqn.ts`](../fqn.ts.md)
- [`src/c4/ops/context.ts`](context.ts.md)
- [`src/c4/ops/operation.ts`](operation.ts.md)
- [`src/c4/ops/plan-views.ts`](plan-views.ts.md)
- [`src/c4/ops/text.ts`](text.ts.md)

## Imported by

- [`src/c4/ops/plan.ts`](plan.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`deleteElements`](#interface-deleteElements) | function | ×1 | ×1 | Deleting takes every use of the deleted elements along: their connections and the view entries, views and `extend`… | `src/c4/ops/plan-delete.ts:68-74` |
| [`pruneDangling`](#interface-pruneDangling) | function | ×1 | ×1 | Hand edits that removed an element leave connections and view entries naming it. Drops every use with an unresolved… | `src/c4/ops/plan-delete.ts:81-84` |

<a id="interface-deleteElements"></a>

**`deleteElements`** · `src/c4/ops/plan-delete.ts:68-74` · function · ×1 files · ×1 uses

```ts
export function deleteElements(c: PlanContext, op: Op<'delete'>): Plan
```

Deleting takes every use of the deleted elements along: their connections and the
view entries, views and `extend` blocks naming them.

<a id="interface-pruneDangling"></a>

**`pruneDangling`** · `src/c4/ops/plan-delete.ts:81-84` · function · ×1 files · ×1 uses

```ts
export function pruneDangling(c: PlanContext): Plan
```

Hand edits that removed an element leave connections and view entries naming it.
Drops every use with an unresolved reference, so deleting an element in text takes
its uses along as the diagram does.
