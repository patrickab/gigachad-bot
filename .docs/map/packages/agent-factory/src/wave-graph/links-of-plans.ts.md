# `packages/agent-factory/src/wave-graph/links-of-plans.ts`

The pure rules that turn links between plans, which a plan record's `after` held before links named goals, into links…

## Directory

- [`packages/agent-factory/src/wave-graph/`](../wave-graph.md)

## Imports

- [`packages/agent-factory/src/wave-graph/goal-links.ts`](goal-links.ts.md)

## Imported by

- [`packages/agent-factory/src/plan/plan-links.ts`](../plan/plan-links.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`goalsOf`](#interface-goalsOf) | constant | ×1 | ×1 |  | `packages/agent-factory/src/wave-graph/links-of-plans.ts:14` |
| [`linkGoalsByLines`](#interface-linkGoalsByLines) | function | ×1 | ×2 | Turns `lines` of `plan` one after another; a line that cannot be turned keeps none of the others from it. | `packages/agent-factory/src/wave-graph/links-of-plans.ts:51-60` |
| [`planLinkLines`](#interface-planLinkLines) | constant | ×1 | ×4 |  | `packages/agent-factory/src/wave-graph/links-of-plans.ts:13` |

<a id="interface-goalsOf"></a>

**`goalsOf`** · `packages/agent-factory/src/wave-graph/links-of-plans.ts:14` · constant · ×1 files · ×1 uses

```ts
export const goalsOf
```

<a id="interface-linkGoalsByLines"></a>

**`linkGoalsByLines`** · `packages/agent-factory/src/wave-graph/links-of-plans.ts:51-60` · function · ×1 files · ×2 uses

```ts
export function linkGoalsByLines(plan: Item, lines: readonly string[], plans: readonly Item[], specifications: readonly Item[]): { specifications: readonly Item[]; left: LeftLine[] }
```

Turns `lines` of `plan` one after another; a line that cannot be turned keeps none of the others from it.

<a id="interface-planLinkLines"></a>

**`planLinkLines`** · `packages/agent-factory/src/wave-graph/links-of-plans.ts:13` · constant · ×1 files · ×4 uses

```ts
export const planLinkLines
```
