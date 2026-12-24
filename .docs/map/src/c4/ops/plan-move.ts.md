# `src/c4/ops/plan-move.ts`

Plans moving a diagram element under another parent, rewriting every reference to it and its children.

Moving an element changes its full name and that of everything inside it, and references may sit in any file. The element's text is cut, re-indented and pasted under the new parent, and qualified references into it become absolute names.

Consumes:
- All resolved references of the workspace with the element each one points to

Provides:
- The edits of the move and the old-to-new name that saved positions follow

Invariants:
- References inside the moved text are rewritten in the cut block, those outside as separate edits, so no edits overlap

Facts:
- Correctness is not proven here: the batch runner compares the model before and after and refuses a mismatch
- An element cannot move into itself or next to a sibling of the same name; it is not renamed to fit
- A dotted reference is replaced as a whole chain, and only when its last part lies in the moved subtree
- An element moved to the top level goes into the window's file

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
