# `agents/contracts/submit-report.ts`

Defines how a scout agent hands over its report, as one text.

Consumes:
- The hand-over contract type

Provides:
- The `submit_report` hand-over

Facts:
- The schema accepts a blank report; the factory's receiver check (`checkSubmitReport` in agent-factory) refuses one

## Directory

- [`agents/contracts/`](../contracts.md)

## Imports

- [`agents/contracts/contract.ts`](contract.ts.md)

## Imported by

- [`agents/contracts/index.ts`](index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SUBMIT_REPORT`](#interface-SUBMIT_REPORT) | constant | ×1 | ×2 |  | `agents/contracts/submit-report.ts:11-15` |
| [`SubmitReport`](#interface-SubmitReport) | type | ×1 | ×0 |  | `agents/contracts/submit-report.ts:9` |

<a id="interface-SUBMIT_REPORT"></a>

**`SUBMIT_REPORT`** · `agents/contracts/submit-report.ts:11-15` · constant · ×1 files · ×2 uses

```ts
export const SUBMIT_REPORT: AgentContract<SubmitReport>
```

<a id="interface-SubmitReport"></a>

**`SubmitReport`** · `agents/contracts/submit-report.ts:9` · type · ×1 files · ×0 uses

```ts
export type SubmitReport
```
