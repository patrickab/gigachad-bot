# `src/c4/ops/plan-views.ts`

Planners that edit a view's `include`/`exclude` rules, and the follow-up that makes a gesture's visible effect match…

## Directory

- [`src/c4/ops/`](../ops.md)

## Imports

- [`src/c4/ast.ts`](../ast.ts.md)
- [`src/c4/ops/context.ts`](context.ts.md)
- [`src/c4/ops/operation.ts`](operation.ts.md)
- [`src/c4/ops/text.ts`](text.ts.md)
- [`src/c4/workspace.ts`](../workspace.ts.md)

## Imported by

- [`src/c4/ops/apply.ts`](apply.ts.md)
- [`src/c4/ops/plan-delete.ts`](plan-delete.ts.md)
- [`src/c4/ops/plan.ts`](plan.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`dropEntries`](#interface-dropEntries) | function | ×1 | ×1 | Drops the given entries from their rules; a rule left empty goes entirely. | `src/c4/ops/plan-views.ts:38-53` |
| [`followUp`](#interface-followUp) | function | ×1 | ×1 | A follow-up that makes a gesture's visible effect match the view: a new element drawn in a view the view's rules do not… | `src/c4/ops/plan-views.ts:97-113` |
| [`includeInView`](#interface-includeInView) | function | ×1 | ×1 |  | `src/c4/ops/plan-views.ts:60-77` |
| [`predicates`](#interface-predicates) | function | ×1 | ×1 | Every `include`/`exclude` rule of a view, with the element each plain entry names. | `src/c4/ops/plan-views.ts:18-28` |
| [`removeFromView`](#interface-removeFromView) | function | ×1 | ×1 | Drops the element's own include; when something broader still draws it, excludes it by name. | `src/c4/ops/plan-views.ts:80-89` |

<a id="interface-dropEntries"></a>

**`dropEntries`** · `src/c4/ops/plan-views.ts:38-53` · function · ×1 files · ×1 uses

```ts
export function dropEntries(c: PlanContext, view: ViewNode, doomed: Set<AstNode>): TextEdit[]
```

Drops the given entries from their rules; a rule left empty goes entirely.

<a id="interface-followUp"></a>

**`followUp`** · `src/c4/ops/plan-views.ts:97-113` · function · ×1 files · ×1 uses

```ts
export async function followUp(ws: Workspace, operation: Operation, created: string | null): Promise<Operation | null>
```

A follow-up that makes a gesture's visible effect match the view: a new
element drawn in a view the view's rules do not reach, or one whose exclusion
was dropped but no rule reaches, gets included by name; an element still drawn
after its own include went is excluded by name.

<a id="interface-includeInView"></a>

**`includeInView`** · `src/c4/ops/plan-views.ts:60-77` · function · ×1 files · ×1 uses

```ts
export function includeInView(c: PlanContext, op: Op<'includeInView'>): Plan
```

<a id="interface-predicates"></a>

**`predicates`** · `src/c4/ops/plan-views.ts:18-28` · function · ×1 files · ×1 uses

```ts
export function predicates(c: PlanContext, view: ViewNode)
```

Every `include`/`exclude` rule of a view, with the element each plain entry names.

<a id="interface-removeFromView"></a>

**`removeFromView`** · `src/c4/ops/plan-views.ts:80-89` · function · ×1 files · ×1 uses

```ts
export function removeFromView(c: PlanContext, op: Op<'removeFromView'>): Plan
```

Drops the element's own include; when something broader still draws it, excludes it by name.
