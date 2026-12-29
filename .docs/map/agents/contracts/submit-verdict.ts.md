# `agents/contracts/submit-verdict.ts`

Defines the verdict a reviewer agent hands over: findings, earlier ones settled, UI checks and a user report.

Consumes:
- The shared severity and earlier finding shapes

Provides:
- The `submit_verdict` hand-over, where an empty findings list means the change is fine
- Settling of earlier findings by id, separate from new findings
- Results of UI checks in the running preview: passed, failed or not_checked

Facts:
- The conditional refusals (a rejecting finding without a failing scenario, a blank fix, a failed check without a screenshot) are not in the schema: the receiver enforces them
- A failing UI check does not reject by itself: it also needs a critical finding

## Directory

- [`agents/contracts/`](../contracts.md)

## Imports

- [`agents/contracts/contract.ts`](contract.ts.md)
- [`agents/contracts/shapes.ts`](shapes.ts.md)

## Imported by

- [`agents/contracts/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SUBMIT_VERDICT`](#interface-SUBMIT_VERDICT) | constant | ×1 | ×2 |  | `agents/contracts/submit-verdict.ts:53-57` |
| [`SubmitVerdict`](#interface-SubmitVerdict) | type | ×1 | ×0 |  | `agents/contracts/submit-verdict.ts:51` |

<a id="interface-SUBMIT_VERDICT"></a>

**`SUBMIT_VERDICT`** · `agents/contracts/submit-verdict.ts:53-57` · constant · ×1 files · ×2 uses

```ts
export const SUBMIT_VERDICT: AgentContract<SubmitVerdict>
```

<a id="interface-SubmitVerdict"></a>

**`SubmitVerdict`** · `agents/contracts/submit-verdict.ts:51` · type · ×1 files · ×0 uses

```ts
export type SubmitVerdict
```
