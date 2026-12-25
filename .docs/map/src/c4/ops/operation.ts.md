# `src/c4/ops/operation.ts`

Defines the structured diagram edits the service applies, what planning one yields and what an edit request answers.

This is the contract between the diagram editor and the service: drawing gestures travel as these named operations rather than as text changes.

Provides:
- The operation list and its fields, sent as JSON in an apply request
- The error type whose message is shown to the user and answered as a 422

Invariants:
- Each operation name needs exactly one planner; the planner table's type enforces it
- The snapshots in a result are the complete set: any other stored snapshot file is stale

Facts:
- The types describe requests but do not check them: operations arrive as unchecked JSON
- A null pin or bend in a layout operation removes the saved one
- The cleanup after a hand edit carries the sources from before that edit; the backend's architecture service sends it, not the diagram editor

## Directory

- [`src/c4/ops/`](../ops.md)

## Imports

- [`src/c4/layout.ts`](../layout.ts.md)
- [`src/c4/ops/text.ts`](text.ts.md)
- [`src/c4/payload.ts`](../payload.ts.md)
- [`src/c4/workspace.ts`](../workspace.ts.md)

## Imported by

- [`src/c4/ops/apply.ts`](apply.ts.md)
- [`src/c4/ops/context.ts`](context.ts.md)
- [`src/c4/ops/pins.ts`](pins.ts.md)
- [`src/c4/ops/plan-delete.ts`](plan-delete.ts.md)
- [`src/c4/ops/plan-elements.ts`](plan-elements.ts.md)
- [`src/c4/ops/plan-files.ts`](plan-files.ts.md)
- [`src/c4/ops/plan-move.ts`](plan-move.ts.md)
- [`src/c4/ops/plan-views.ts`](plan-views.ts.md)
- [`src/c4/ops/plan.ts`](plan.ts.md)
- [`src/c4/ops/text.ts`](text.ts.md)
- [`src/c4/server.ts`](../server.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OperationError`](#interface-OperationError) | class | ×10 | ×33 | A request the current model cannot honour; the message is shown to the user. | `src/c4/ops/operation.ts:44` |
| [`Op`](#interface-Op) | type | ×7 | ×16 | The operation named `K`. | `src/c4/ops/operation.ts:29` |
| [`Plan`](#interface-Plan) | interface | ×6 | ×19 | What one operation does: source edits, plus how saved positions change. | `src/c4/ops/operation.ts:47-55` |
| [`Operation`](#interface-Operation) | type | ×4 | ×6 |  | `src/c4/ops/operation.ts:7-24` |
| [`ApplyResult`](#interface-ApplyResult) | interface | ×1 | ×1 |  | `src/c4/ops/operation.ts:31-41` |
| [`OperationName`](#interface-OperationName) | type | ×1 | ×3 |  | `src/c4/ops/operation.ts:26` |

<a id="interface-OperationError"></a>

**`OperationError`** · `src/c4/ops/operation.ts:44` · class · ×10 files · ×33 uses

```ts
export class OperationError extends Error
```

A request the current model cannot honour; the message is shown to the user.

<a id="interface-Op"></a>

**`Op`** · `src/c4/ops/operation.ts:29` · type · ×7 files · ×16 uses

```ts
export type Op<K extends OperationName>
```

The operation named `K`.

<a id="interface-Plan"></a>

**`Plan`** · `src/c4/ops/operation.ts:47-55` · interface · ×6 files · ×19 uses

```ts
export interface Plan
```

What one operation does: source edits, plus how saved positions change.

<a id="interface-Operation"></a>

**`Operation`** · `src/c4/ops/operation.ts:7-24` · type · ×4 files · ×6 uses

```ts
export type Operation
```

<a id="interface-ApplyResult"></a>

**`ApplyResult`** · `src/c4/ops/operation.ts:31-41` · interface · ×1 files · ×1 uses

```ts
export interface ApplyResult
```

<a id="interface-OperationName"></a>

**`OperationName`** · `src/c4/ops/operation.ts:26` · type · ×1 files · ×3 uses

```ts
export type OperationName
```
