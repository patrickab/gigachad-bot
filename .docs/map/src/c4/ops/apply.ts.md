# `src/c4/ops/apply.ts`

Runs a batch of diagram edits all or nothing, re-parsing and checking the sources after each change of their text.

A drawing gesture in the UI arrives as a list of operations. Each is planned into text edits and position changes; when there are text edits, the edited sources are parsed again before the next is planned, so a later operation sees the earlier one's outcome. Any failure throws, and since nothing is stored here the caller keeps its old sources.

Consumes:
- Workspace sources, saved positions, the operation list and the file new top-level elements go into

Provides:
- Edited sources, the full set of snapshot files, the new model and what each operation created
- A refusal when an edit would introduce a new parse error

Invariants:
- Errors that existed before an edit do not block it; only added ones do
- An edit that renames elements must give the same elements and relations under the mapping, or it is refused

Facts:
- Known errors are matched by message and count, not by file
- The rename check compares names, kinds and relation titles only; descriptions are not compared
- A follow-up edit runs directly after the operation it completes and is not reported in `created`
- Every operation that edits text costs one full re-parse

## Directory

- [`src/c4/ops/`](../ops.md)

## Imports

- [`src/c4/fqn.ts`](../fqn.ts.md)
- [`src/c4/layout.ts`](../layout.ts.md)
- [`src/c4/ops/context.ts`](context.ts.md)
- [`src/c4/ops/operation.ts`](operation.ts.md)
- [`src/c4/ops/pins.ts`](pins.ts.md)
- [`src/c4/ops/plan-views.ts`](plan-views.ts.md)
- [`src/c4/ops/plan.ts`](plan.ts.md)
- [`src/c4/ops/text.ts`](text.ts.md)
- [`src/c4/payload.ts`](../payload.ts.md)
- [`src/c4/workspace.ts`](../workspace.ts.md)

## Imported by

- [`src/c4/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`applyOperations`](#interface-applyOperations) | function | ×1 | ×1 | Applies `operations` in order, all or nothing. `home` is the file new top-level elements are written into (the window's… | `src/c4/ops/apply.ts:83-99` |

<a id="interface-applyOperations"></a>

**`applyOperations`** · `src/c4/ops/apply.ts:83-99` · function · ×1 files · ×1 uses

```ts
export async function applyOperations(sources: Sources, pins: Pins, operations: Operation[], home: string | null): Promise<ApplyResult>
```

Applies `operations` in order, all or nothing. `home` is the file new
top-level elements are written into (the window's file). Saved positions
(`pins`) follow renames, take `layout` operations, and come back as the
snapshot files of every pinned view.
