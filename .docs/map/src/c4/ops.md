# `src/c4/ops`

Turns edits a user makes in an architecture diagram into changes of the diagram's LikeC4 source text.

Diagrams are stored as hand-editable text in the LikeC4 language, so drawing, renaming or deleting something must rewrite that text without disturbing its formatting or leaving broken references.

The list of named operations, defined in `operation.ts`, comes from the diagram editor, or from the backend itself when source text was saved or a source file deleted. `apply.ts` takes them one at a time: `plan.ts` hands each to its planner, which returns text edits and changes to saved positions; the edits are applied and the sources parsed again before the next operation. After each operation `apply.ts` also asks `plan-views.ts` whether a follow-up is needed, for example when a view still does not show an added element. Any failure or new parse error refuses the whole batch, and since nothing is stored here the caller keeps its old sources.

## Boundaries

- Nothing here stores anything: sources and saved positions come in with the call and go back in the result
- Text edits hold offsets into the current source and are void once another edit is applied

## Where to change

- Add a new kind of diagram edit: `src/c4/ops/operation.ts`, `src/c4/ops/plan.ts`
- Change the folder and file layout new systems, modules and views get: `src/c4/ops/plan-files.ts`
- Fix references or views left wrong after a move or a delete: `src/c4/ops/plan-delete.ts`, `src/c4/ops/plan-move.ts`, `src/c4/ops/plan-views.ts`

## Parent

- [`src/c4/`](../c4.md)

## Contents

| Name                                          | Description |
| --------------------------------------------- | --- |
| [`apply.ts`](ops/apply.ts.md)                 | Runs a batch of diagram edits all or nothing, re-parsing and checking the sources after each change of their text. |
| [`context.ts`](ops/context.ts.md)             | Shared toolkit of the diagram edit planners: finds elements and builds text edits that fit the source's layout. |
| [`ids.ts`](ops/ids.ts.md)                     | Derives identifiers for new diagram elements, views and files from their titles and makes them unique. |
| [`operation.ts`](ops/operation.ts.md)         | Defines the structured diagram edits the service applies, what planning one yields and what an edit request answers. |
| [`pins.ts`](ops/pins.ts.md)                   | Updates saved diagram positions when elements are renamed or moved and when the user arranges a view. |
| [`plan-delete.ts`](ops/plan-delete.ts.md)     | Plans deletions in a diagram, taking connections, scoped views, extend blocks and view entries of the element along. |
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
| [`Operation`](ops/operation.ts.md#interface-Operation) | type | ×1 | ×2 |  | `src/c4/ops/operation.ts:7-24` |
| [`OperationError`](ops/operation.ts.md#interface-OperationError) | class | ×1 | ×10 | A request the current model cannot honour; the message is shown to the user. | `src/c4/ops/operation.ts:43` |
| [`applyOperations`](ops/apply.ts.md#interface-applyOperations) | function | ×1 | ×1 | Applies `operations` in order, all or nothing; `home` is the file new top-level elements go into. | `src/c4/ops/apply.ts:78-94` |
| [`isOperationName`](ops/plan.ts.md#interface-isOperationName) | constant | ×1 | ×1 |  | `src/c4/ops/plan.ts:39` |

**`Operation`** · `src/c4/ops/operation.ts:7-24` · type · ×1 files · ×2 uses

```ts
export type Operation
```

**`OperationError`** · `src/c4/ops/operation.ts:43` · class · ×1 files · ×10 uses

```ts
export class OperationError extends Error
```

A request the current model cannot honour; the message is shown to the user.

**`applyOperations`** · `src/c4/ops/apply.ts:78-94` · function · ×1 files · ×1 uses

```ts
export async function applyOperations(sources: Sources, layouts: SavedLayouts, operations: Operation[], home: string | null): Promise<ApplyResult>
```

Applies `operations` in order, all or nothing; `home` is the file new top-level elements go into.

**`isOperationName`** · `src/c4/ops/plan.ts:39` · constant · ×1 files · ×1 uses

```ts
export const isOperationName
```
