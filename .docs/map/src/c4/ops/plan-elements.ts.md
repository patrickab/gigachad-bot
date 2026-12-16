# `src/c4/ops/plan-elements.ts`

Planners that add elements and connections or edit their properties in place.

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
| [`setKind`](#interface-setKind) | function | ×1 | ×1 |  | `src/c4/ops/plan-elements.ts:95-101` |
| [`setLabel`](#interface-setLabel) | function | ×1 | ×1 |  | `src/c4/ops/plan-elements.ts:103-116` |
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

**`setKind`** · `src/c4/ops/plan-elements.ts:95-101` · function · ×1 files · ×1 uses

```ts
export async function setKind(c: PlanContext, op: Op<'setKind'>): Promise<Plan>
```

<a id="interface-setLabel"></a>

**`setLabel`** · `src/c4/ops/plan-elements.ts:103-116` · function · ×1 files · ×1 uses

```ts
export function setLabel(c: PlanContext, op: Op<'setLabel'>): Plan
```

<a id="interface-setTitle"></a>

**`setTitle`** · `src/c4/ops/plan-elements.ts:46-57` · function · ×1 files · ×1 uses

```ts
export function setTitle(c: PlanContext, op: Op<'setTitle'>): Plan
```
