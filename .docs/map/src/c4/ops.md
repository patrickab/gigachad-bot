# `src/c4/ops`

?

## Parent

- [`src/c4/`](../c4.md)

## Contents

| Name                                          | Description |
| --------------------------------------------- | --- |
| [`apply.ts`](ops/apply.ts.md)                 | Runs a batch of diagram edits all or nothing, re-parsing and checking the sources after each one. |
| [`context.ts`](ops/context.ts.md)             | Shared toolkit of the diagram edit planners: finds elements and builds text edits that fit the source's layout. |
| [`ids.ts`](ops/ids.ts.md)                     | Derives identifiers for new diagram elements, views and files from their titles and makes them unique. |
| [`operation.ts`](ops/operation.ts.md)         | Defines every diagram edit the UI can request, what planning one yields and what the service answers. |
| [`pins.ts`](ops/pins.ts.md)                   | Updates saved diagram positions when elements are renamed or moved and when the user arranges a view. |
| [`plan-delete.ts`](ops/plan-delete.ts.md)     | Plans deletions in a diagram, removing everything that refers to a deleted element along with it. |
| [`plan-elements.ts`](ops/plan-elements.ts.md) | Plans adding elements and connections to a diagram and editing their title, description, kind or label. |
| [`plan-files.ts`](ops/plan-files.ts.md)       | Plans new diagram files: a system in its own folder, a module beside it, a saved view, or a file's own view. |
| [`plan-move.ts`](ops/plan-move.ts.md)         | Plans moving a diagram element under another parent, rewriting every reference to it and its children. |
| [`plan-views.ts`](ops/plan-views.ts.md)       | Plans showing or hiding elements in a diagram view by editing the view's include and exclude rules. |
| [`plan.ts`](ops/plan.ts.md)                   | Routes each requested diagram edit to the planner that works out its source and position changes. |
| [`text.ts`](ops/text.ts.md)                   | Text helpers for editing diagram source: applying edits, indentation, quoting and block building. |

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
