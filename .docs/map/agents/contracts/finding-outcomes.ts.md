# `agents/contracts/finding-outcomes.ts`

Defines how a scout that judges recorded findings reports what became of each one it checked in the code.

A finding is a recorded problem of the code; the outcome says whether it is real, a duplicate or to be closed, and can explain it in plain words with possible solutions.

Consumes:
- The shared impact levels and non-blank text shape

Provides:
- The `finding_outcomes` hand-over with one outcome and reason per finding
- The closing outcomes: not-real, not-worth, fixed, outdated
- The levels of gain, complexity and effort, and at most 3 solutions per explanation

Facts:
- `duplicate_of`, `gain`, `complexity` and `explanation` are required only by their descriptions: the schema accepts them absent or null
- That `recommended` lies below the number of solutions is not checked by the schema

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
| [`CLOSING_OUTCOMES`](#interface-CLOSING_OUTCOMES) | constant | ×1 | ×0 |  | `agents/contracts/finding-outcomes.ts:9` |
| [`FINDING_OUTCOMES`](#interface-FINDING_OUTCOMES) | constant | ×1 | ×2 |  | `agents/contracts/finding-outcomes.ts:65-69` |
| [`FindingOutcomes`](#interface-FindingOutcomes) | type | ×1 | ×0 |  | `agents/contracts/finding-outcomes.ts:63` |
| [`LEVELS`](#interface-LEVELS) | constant | ×1 | ×0 | How large a gain, an added complexity or an effort is. | `agents/contracts/finding-outcomes.ts:7` |
| [`MAX_SOLUTIONS`](#interface-MAX_SOLUTIONS) | constant | ×1 | ×0 |  | `agents/contracts/finding-outcomes.ts:12` |
| [`OUTCOMES`](#interface-OUTCOMES) | constant | ×1 | ×0 |  | `agents/contracts/finding-outcomes.ts:10` |

<a id="interface-CLOSING_OUTCOMES"></a>

**`CLOSING_OUTCOMES`** · `agents/contracts/finding-outcomes.ts:9` · constant · ×1 files · ×0 uses

```ts
export const CLOSING_OUTCOMES
```

<a id="interface-FINDING_OUTCOMES"></a>

**`FINDING_OUTCOMES`** · `agents/contracts/finding-outcomes.ts:65-69` · constant · ×1 files · ×2 uses

```ts
export const FINDING_OUTCOMES: AgentContract<FindingOutcomes>
```

<a id="interface-FindingOutcomes"></a>

**`FindingOutcomes`** · `agents/contracts/finding-outcomes.ts:63` · type · ×1 files · ×0 uses

```ts
export type FindingOutcomes
```

<a id="interface-LEVELS"></a>

**`LEVELS`** · `agents/contracts/finding-outcomes.ts:7` · constant · ×1 files · ×0 uses

```ts
export const LEVELS
```

How large a gain, an added complexity or an effort is.

<a id="interface-MAX_SOLUTIONS"></a>

**`MAX_SOLUTIONS`** · `agents/contracts/finding-outcomes.ts:12` · constant · ×1 files · ×0 uses

```ts
export const MAX_SOLUTIONS
```

<a id="interface-OUTCOMES"></a>

**`OUTCOMES`** · `agents/contracts/finding-outcomes.ts:10` · constant · ×1 files · ×0 uses

```ts
export const OUTCOMES
```
