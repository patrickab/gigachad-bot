# `src/c4/ops/plan-views.ts`

Plans showing or hiding elements in a diagram view by editing the view's include and exclude rules.

A view lists what it draws through rules, some of them wide, so adding or removing one name does not always have the visible effect the user asked for. After the edit a follow-up compares what the view really draws and, where needed, includes or excludes the element by name.

Consumes:
- A view's rules from the syntax tree and the set of elements it draws from the computed model

Provides:
- Edits that show or hide elements in a view
- The follow-up operation the batch runner applies after adding, including or removing
- Removal of single entries from a rule, also used when an element is deleted

Invariants:
- Showing and hiding change only views the workspace calls editable and refuse those with filters or styles; dropping the entries of a deleted element has no such check and changes any element view

Facts:
- Including an excluded element first drops the exclusion; whether another rule then draws it is only known after a re-parse
- Only a bare reference counts as naming an element; one with a selector such as `x.*` does not
- A rule that loses an entry is rewritten from the kept entries joined by commas, so comments between them are lost
- Including with descendants always appends a rule, even when the element is already named

## Directory

- [`src/c4/ops/`](../ops.md)

## Imports

- [`src/c4/ast.ts`](../ast.ts.md)
- [`src/c4/ops/context.ts`](context.ts.md)
- [`src/c4/ops/operation.ts`](operation.ts.md)
- [`src/c4/ops/text.ts`](text.ts.md)
- [`src/c4/wire.ts`](../wire.ts.md)
- [`src/c4/workspace.ts`](../workspace.ts.md)

## Imported by

- [`src/c4/ops/apply.ts`](apply.ts.md)
- [`src/c4/ops/plan-delete.ts`](plan-delete.ts.md)
- [`src/c4/ops/plan.ts`](plan.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`dropEntries`](#interface-dropEntries) | function | ×1 | ×1 | A rule left empty goes entirely. | `src/c4/ops/plan-views.ts:38-53` |
| [`followUp`](#interface-followUp) | function | ×1 | ×1 | The extra operation needed when the view does not yet show what `operation` intended: an element no rule reaches is… | `src/c4/ops/plan-views.ts:95-111` |
| [`includeInView`](#interface-includeInView) | function | ×1 | ×1 |  | `src/c4/ops/plan-views.ts:60-77` |
| [`predicates`](#interface-predicates) | function | ×1 | ×1 | The view's `include`/`exclude` rules, with the element each plain entry names. | `src/c4/ops/plan-views.ts:19-29` |
| [`removeFromView`](#interface-removeFromView) | function | ×1 | ×1 | Drops the element's own include, or excludes it by name when it has none. | `src/c4/ops/plan-views.ts:80-89` |

<a id="interface-dropEntries"></a>

**`dropEntries`** · `src/c4/ops/plan-views.ts:38-53` · function · ×1 files · ×1 uses

```ts
export function dropEntries(c: PlanContext, view: ViewNode, doomed: Set<AstNode>): TextEdit[]
```

A rule left empty goes entirely.

<a id="interface-followUp"></a>

**`followUp`** · `src/c4/ops/plan-views.ts:95-111` · function · ×1 files · ×1 uses

```ts
export async function followUp(ws: Workspace, operation: Operation, created: string | null): Promise<Operation | null>
```

The extra operation needed when the view does not yet show what `operation` intended:
an element no rule reaches is included by name, one still drawn after its removal is excluded.

<a id="interface-includeInView"></a>

**`includeInView`** · `src/c4/ops/plan-views.ts:60-77` · function · ×1 files · ×1 uses

```ts
export function includeInView(c: PlanContext, op: Op<'includeInView'>): Plan
```

<a id="interface-predicates"></a>

**`predicates`** · `src/c4/ops/plan-views.ts:19-29` · function · ×1 files · ×1 uses

```ts
export function predicates(c: PlanContext, view: ViewNode)
```

The view's `include`/`exclude` rules, with the element each plain entry names.

<a id="interface-removeFromView"></a>

**`removeFromView`** · `src/c4/ops/plan-views.ts:80-89` · function · ×1 files · ×1 uses

```ts
export function removeFromView(c: PlanContext, op: Op<'removeFromView'>): Plan
```

Drops the element's own include, or excludes it by name when it has none.
