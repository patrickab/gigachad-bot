# `agents/contracts/page-verdicts.ts`

Defines how a scout that checks repository map pages reports its verdict on each page and the errors found.

Consumes:
- The shared code finding and non-blank text shapes

Provides:
- The `page_verdicts` hand-over: per page holds or corrected, each correction with its error kind and source lines
- The searches run for kept absolute words, wrong documentation the scout cannot change, and optional code findings
- The list of error kinds

Facts:
- The refusal of a page that holds an absolute word but names none is for the receiver: the schema does not check it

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
| [`ERROR_KINDS`](#interface-ERROR_KINDS) | constant | ×1 | ×0 |  | `agents/contracts/page-verdicts.ts:9` |
| [`PAGE_VERDICTS`](#interface-PAGE_VERDICTS) | constant | ×1 | ×2 |  | `agents/contracts/page-verdicts.ts:55-59` |
| [`PAGE_VERDICT_CHOICES`](#interface-PAGE_VERDICT_CHOICES) | constant | ×1 | ×0 |  | `agents/contracts/page-verdicts.ts:11` |
| [`PageVerdicts`](#interface-PageVerdicts) | type | ×1 | ×0 |  | `agents/contracts/page-verdicts.ts:53` |

<a id="interface-ERROR_KINDS"></a>

**`ERROR_KINDS`** · `agents/contracts/page-verdicts.ts:9` · constant · ×1 files · ×0 uses

```ts
export const ERROR_KINDS
```

<a id="interface-PAGE_VERDICTS"></a>

**`PAGE_VERDICTS`** · `agents/contracts/page-verdicts.ts:55-59` · constant · ×1 files · ×2 uses

```ts
export const PAGE_VERDICTS: AgentContract<PageVerdicts>
```

<a id="interface-PAGE_VERDICT_CHOICES"></a>

**`PAGE_VERDICT_CHOICES`** · `agents/contracts/page-verdicts.ts:11` · constant · ×1 files · ×0 uses

```ts
export const PAGE_VERDICT_CHOICES
```

<a id="interface-PageVerdicts"></a>

**`PageVerdicts`** · `agents/contracts/page-verdicts.ts:53` · type · ×1 files · ×0 uses

```ts
export type PageVerdicts
```
