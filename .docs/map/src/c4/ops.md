# `src/c4/ops`

?

## Parent

- [`src/c4/`](../c4.md)

## Contents

| Name                                          | Description |
| --------------------------------------------- | --- |
| [`apply.ts`](ops/apply.ts.md)                 | Applies a batch of operations all or nothing, checking each edited model before moving on and carrying saved positions… |
| [`context.ts`](ops/context.ts.md)             | What every planner works against: the parsed workspace, the window's file, and the syntax-tree-aware edit builders they… |
| [`ids.ts`](ops/ids.ts.md)                     | Element ids: derived from titles, made unique. |
| [`operation.ts`](ops/operation.ts.md)         | The structured edits the UI requests, and what planning one produces. |
| [`pins.ts`](ops/pins.ts.md)                   | Saved positions: following renames and applying `layout` patches. |
| [`plan-delete.ts`](ops/plan-delete.ts.md)     | Planners that delete elements and connections, taking every use along. |
| [`plan-elements.ts`](ops/plan-elements.ts.md) | Planners that add elements and connections or edit their properties in place. |
| [`plan-files.ts`](ops/plan-files.ts.md)       | Planners that create whole files: systems, modules, saved views, a file's view. |
| [`plan-move.ts`](ops/plan-move.ts.md)         | Planner that moves an element, rewriting every reference to it. |
| [`plan-views.ts`](ops/plan-views.ts.md)       | Planners that edit a view's `include`/`exclude` rules, and the follow-up that makes a gesture's visible effect match… |
| [`plan.ts`](ops/plan.ts.md)                   | One planner per operation: what source edits and position changes it makes. |
| [`text.ts`](ops/text.ts.md)                   | Pure source-text helpers: edits, offsets, indentation and LikeC4 literals. |

## Imports from

- [`src/c4/`](../c4.md)

## Imported by

- [`src/c4/`](../c4.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Operation`](ops/operation.ts.md#interface-Operation) | type | ×1 | ×1 |  | `src/c4/ops/operation.ts:7-23` |
| [`OperationError`](ops/operation.ts.md#interface-OperationError) | class | ×1 | ×9 | A request the current model cannot honour; the message is shown to the user. | `src/c4/ops/operation.ts:43` |
| [`applyOperations`](ops/apply.ts.md#interface-applyOperations) | function | ×1 | ×1 | Applies `operations` in order, all or nothing. `home` is the file new top-level elements are written into (the window's… | `src/c4/ops/apply.ts:83-99` |

**`Operation`** · `src/c4/ops/operation.ts:7-23` · type · ×1 files · ×1 uses

```ts
export type Operation
```

**`OperationError`** · `src/c4/ops/operation.ts:43` · class · ×1 files · ×9 uses

```ts
export class OperationError extends Error
```

A request the current model cannot honour; the message is shown to the user.

**`applyOperations`** · `src/c4/ops/apply.ts:83-99` · function · ×1 files · ×1 uses

```ts
export async function applyOperations(sources: Sources, pins: Pins, operations: Operation[], home: string | null): Promise<ApplyResult>
```

Applies `operations` in order, all or nothing. `home` is the file new
top-level elements are written into (the window's file). Saved positions
(`pins`) follow renames, take `layout` operations, and come back as the
snapshot files of every pinned view.
