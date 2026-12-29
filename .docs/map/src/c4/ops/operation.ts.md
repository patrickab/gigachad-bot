# `src/c4/ops/operation.ts`

Defines what planning and applying a diagram edit yield, and the error that refuses one with a message for the user.

The edit planners, the batch runner and the server share these shapes. The edit operations themselves and their fields are part of the diagram service's request and answer types in `src/c4/wire.ts`.

Consumes:
- The operation list in src/c4/wire.ts, from whose `op` names the planners' operation types are derived

Provides:
- What one planner returns: source edits, renames, saved-position changes and what it created
- What applying a batch yields: sources, snapshot files, the model and one `created` entry per operation
- The error type whose message is shown to the user and answered as a 422

Invariants:
- The snapshots in a result are the complete set: any other stored snapshot file is stale

## Directory

- [`src/c4/ops/`](../ops.md)

## Imports

- [`src/c4/layout.ts`](../layout.ts.md)
- [`src/c4/ops/text.ts`](text.ts.md)
- [`src/c4/wire.ts`](../wire.ts.md)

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
| [`OperationError`](#interface-OperationError) | class | ×10 | ×34 | A request the current model cannot honour; the message is shown to the user. | `src/c4/ops/operation.ts:23` |
| [`Op`](#interface-Op) | type | ×7 | ×17 |  | `src/c4/ops/operation.ts:8` |
| [`Plan`](#interface-Plan) | interface | ×6 | ×20 | What one operation does: source edits, plus how saved positions change. | `src/c4/ops/operation.ts:26-34` |
| [`ApplyResult`](#interface-ApplyResult) | interface | ×1 | ×1 |  | `src/c4/ops/operation.ts:10-20` |
| [`OperationName`](#interface-OperationName) | type | ×1 | ×4 |  | `src/c4/ops/operation.ts:6` |

<a id="interface-OperationError"></a>

**`OperationError`** · `src/c4/ops/operation.ts:23` · class · ×10 files · ×34 uses

```ts
export class OperationError extends Error
```

A request the current model cannot honour; the message is shown to the user.

<a id="interface-Op"></a>

**`Op`** · `src/c4/ops/operation.ts:8` · type · ×7 files · ×17 uses

```ts
export type Op<K extends OperationName>
```

<a id="interface-Plan"></a>

**`Plan`** · `src/c4/ops/operation.ts:26-34` · interface · ×6 files · ×20 uses

```ts
export interface Plan
```

What one operation does: source edits, plus how saved positions change.

<a id="interface-ApplyResult"></a>

**`ApplyResult`** · `src/c4/ops/operation.ts:10-20` · interface · ×1 files · ×1 uses

```ts
export interface ApplyResult
```

<a id="interface-OperationName"></a>

**`OperationName`** · `src/c4/ops/operation.ts:6` · type · ×1 files · ×4 uses

```ts
export type OperationName
```
