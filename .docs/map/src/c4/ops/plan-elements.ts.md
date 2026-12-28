# `src/c4/ops/plan-elements.ts`

Plans adding elements and connections to a diagram and editing their title, description, kind or label.

Consumes:
- The parsed workspace: known element kinds, sibling names and the declaration of the edited element

Provides:
- Minimal text edits that leave the rest of a declaration as written
- The saved position of an element that was drawn at a spot, unless that view's layout file is unreadable

Invariants:
- Properties stand before nested elements in a body, so a new property goes after the last property or tag

Facts:
- The end of a connection's target is read from the target node: a lookup by property name finds nothing for a dotted reference like `shop.api`
- A new property goes to the end of the last property's line, after a trailing comment; when the body closes on that line, directly after the property
- A nested element that opens on the last property's line and spans lines is not handled: the new property lands inside the nested body
- An element drawn without a parent on a view scoped to an element becomes that element's child
- A connection is written once, into the file of its source element, and not into any view
- A second inline string after the title is LikeC4's summary, not the description
- A title in the body takes precedence over the inline one when both could be edited
- A connection from an element to itself is refused

## Directory

- [`src/c4/ops/`](../ops.md)

## Imports

- [`src/c4/ast.ts`](../ast.ts.md)
- [`src/c4/ops/context.ts`](context.ts.md)
- [`src/c4/ops/ids.ts`](ids.ts.md)
- [`src/c4/ops/operation.ts`](operation.ts.md)
- [`src/c4/ops/pins.ts`](pins.ts.md)
- [`src/c4/ops/text.ts`](text.ts.md)

## Imported by

- [`src/c4/ops/plan.ts`](plan.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`addElement`](#interface-addElement) | function | ×1 | ×1 |  | `src/c4/ops/plan-elements.ts:15-33` |
| [`addRelation`](#interface-addRelation) | function | ×1 | ×1 |  | `src/c4/ops/plan-elements.ts:35-44` |
| [`setDescription`](#interface-setDescription) | function | ×1 | ×1 |  | `src/c4/ops/plan-elements.ts:59-75` |
| [`setKind`](#interface-setKind) | function | ×1 | ×1 |  | `src/c4/ops/plan-elements.ts:96-102` |
| [`setLabel`](#interface-setLabel) | function | ×1 | ×1 |  | `src/c4/ops/plan-elements.ts:104-118` |
| [`setTitle`](#interface-setTitle) | function | ×1 | ×1 |  | `src/c4/ops/plan-elements.ts:46-57` |

<a id="interface-addElement"></a>

**`addElement`** · `src/c4/ops/plan-elements.ts:15-33` · function · ×1 files · ×1 uses

```ts
export async function addElement(c: PlanContext, op: Op<'addElement'>): Promise<Plan>
```

<a id="interface-addRelation"></a>

**`addRelation`** · `src/c4/ops/plan-elements.ts:35-44` · function · ×1 files · ×1 uses

```ts
export async function addRelation(c: PlanContext, op: Op<'addRelation'>): Promise<Plan>
```

<a id="interface-setDescription"></a>

**`setDescription`** · `src/c4/ops/plan-elements.ts:59-75` · function · ×1 files · ×1 uses

```ts
export function setDescription(c: PlanContext, op: Op<'setDescription'>): Plan
```

<a id="interface-setKind"></a>

**`setKind`** · `src/c4/ops/plan-elements.ts:96-102` · function · ×1 files · ×1 uses

```ts
export async function setKind(c: PlanContext, op: Op<'setKind'>): Promise<Plan>
```

<a id="interface-setLabel"></a>

**`setLabel`** · `src/c4/ops/plan-elements.ts:104-118` · function · ×1 files · ×1 uses

```ts
export function setLabel(c: PlanContext, op: Op<'setLabel'>): Plan
```

<a id="interface-setTitle"></a>

**`setTitle`** · `src/c4/ops/plan-elements.ts:46-57` · function · ×1 files · ×1 uses

```ts
export function setTitle(c: PlanContext, op: Op<'setTitle'>): Plan
```
