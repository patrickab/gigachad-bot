# `src/c4/ops/apply.ts`

Applies a batch of operations all or nothing, checking each edited model before moving on and carrying saved positions…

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
