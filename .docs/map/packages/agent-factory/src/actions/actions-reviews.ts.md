# `packages/agent-factory/src/actions/actions-reviews.ts`

Actions that export review findings and review prompts, patches and reports for programs that keep them

Consumes:
- The review export of the statistics (`stats/reviews-export.ts`)

Provides:
- `reviews.findings`: one row per review finding with what became of it, all or from a given time
- `reviews.texts`: prompt, patch and report of 1 to 50 review ids; unknown ids give no row

Facts:
- Neither action has a view, so no agent is offered them
- A finding carried over to later reviews is the row of the review that raised it
- A workspace review's finding has only its content, without answers, ruling or point

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/stats/reviews-export.ts`](../stats/reviews-export.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action-loading.ts`](action-loading.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`REVIEWS`](#interface-REVIEWS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/actions/actions-reviews.ts:8-41` |

<a id="interface-REVIEWS"></a>

**`REVIEWS`** · `packages/agent-factory/src/actions/actions-reviews.ts:8-41` · constant · ×0 files · ×0 uses

```ts
export const REVIEWS
```
