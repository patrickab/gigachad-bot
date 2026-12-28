# `packages/memory-store/ts/exploration/explainer.ts`

Words the request to the explainer agent, reads its answer and decides what that does to the findings.

Consumes:
- The finding records
- The agent contract `finding_outcomes`, which gives the form of the answer

Provides:
- The request of a run without the form of the answer, which the caller adds or asks for by the contract
- The explainer's answer is the typed value, else the last fenced `json` block of its report, checked against the contract; anything else is refused
- Which findings wait for an explanation; after two failures a finding is no longer waiting

Facts:
- An answer that does not fit the contract loses every outcome of the run; a fitting outcome that cannot be applied (unknown id, missing rating, duplicate without original, recommended index beyond the solutions) is left out alone
- A report applied again under the same run name changes nothing: closed findings are skipped, a `real` outcome is compared with what is stored, and in a clean-up the name of the run that wrote last is compared
- The explainer cannot close or merge away a finding the user reopened: only a `real` outcome is applied to it

## Directory

- [`packages/memory-store/ts/exploration/`](../exploration.md)

## Imports

- [`packages/memory-store/ts/exploration/records.ts`](records.ts.md)
- [`packages/memory-store/ts/exploration/report-tool.ts`](report-tool.ts.md)
- [`packages/memory-store/ts/exploration/reported.ts`](reported.ts.md)
- [`packages/memory-store/ts/plugin-kit.ts`](../plugin-kit.ts.md)

## Imported by

- [`packages/memory-store/ts/exploration/index.ts`](index.ts.md)
- [`packages/memory-store/ts/exploration/panel.ts`](panel.ts.md)
- [`packages/memory-store/ts/exploration/report.ts`](report.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`isClosedByExplainer`](#interface-isClosedByExplainer) | function | ×3 | ×4 | Whether an explainer closed it, whatever the reason; false for merged duplicates and once reopened. | `packages/memory-store/ts/exploration/explainer.ts:71-73` |
| [`ExplainerRun`](#interface-ExplainerRun) | interface | ×2 | ×5 |  | `packages/memory-store/ts/exploration/explainer.ts:23-30` |
| [`ExplanationState`](#interface-ExplanationState) | type | ×2 | ×2 |  | `packages/memory-store/ts/exploration/explainer.ts:51` |
| [`FindingOutcome`](#interface-FindingOutcome) | type | ×2 | ×2 | An optional field that is null is the same as one left out. | `packages/memory-store/ts/exploration/explainer.ts:34` |
| [`explanationState`](#interface-explanationState) | function | ×2 | ×1 | `exploration` is the path of the exploration that holds `finding`: only reported findings wait for an explanation. | `packages/memory-store/ts/exploration/explainer.ts:54-59` |
| [`leftToCleanUp`](#interface-leftToCleanUp) | function | ×2 | ×1 | Open findings a clean-up requested at `since` has not checked yet; those the user reopened are left out. | `packages/memory-store/ts/exploration/explainer.ts:84-87` |
| [`ExplainerDecision`](#interface-ExplainerDecision) | interface | ×1 | ×1 |  | `packages/memory-store/ts/exploration/explainer.ts:41-47` |
| [`ExplainerReport`](#interface-ExplainerReport) | type | ×1 | ×0 |  | `packages/memory-store/ts/exploration/explainer.ts:32` |
| [`ExplainerRunKind`](#interface-ExplainerRunKind) | type | ×1 | ×0 |  | `packages/memory-store/ts/exploration/explainer.ts:21` |
| [`MAX_CLEANED_TOGETHER`](#interface-MAX_CLEANED_TOGETHER) | constant | ×1 | ×0 | How many findings a run of a clean-up gets at most. | `packages/memory-store/ts/exploration/explainer.ts:18` |
| [`MAX_EXPLAINED_TOGETHER`](#interface-MAX_EXPLAINED_TOGETHER) | constant | ×1 | ×0 | How many findings an automatic run gets at most. | `packages/memory-store/ts/exploration/explainer.ts:16` |
| [`UnusedOutcome`](#interface-UnusedOutcome) | interface | ×1 | ×2 |  | `packages/memory-store/ts/exploration/explainer.ts:36-39` |
| [`briefText`](#interface-briefText) | function | ×1 | ×1 | The request of `run` over the `findings` of its log, without the form of the answer; throws `not_found` for an unknown… | `packages/memory-store/ts/exploration/explainer.ts:294-319` |
| [`checkedOutcomes`](#interface-checkedOutcomes) | function | ×1 | ×1 | `report` without unknown fields; throws `invalid` saying what does not fit the contract. | `packages/memory-store/ts/exploration/explainer.ts:114-120` |
| [`decideExplainerReport`](#interface-decideExplainerReport) | function | ×1 | ×1 | What the `outcomes` of the run `by` do at `date` to the `findings` held. | `packages/memory-store/ts/exploration/explainer.ts:123-179` |
| [`failureChanges`](#interface-failureChanges) | function | ×1 | ×1 | One more failure for each finding of `run` that is still without an explanation. | `packages/memory-store/ts/exploration/explainer.ts:284-287` |
| [`hasExplanationFailed`](#interface-hasExplanationFailed) | function | ×1 | ×1 | Whether explainers have given up on a finding that still needs an explanation. | `packages/memory-store/ts/exploration/explainer.ts:66-68` |
| [`readExplainerAnswer`](#interface-readExplainerAnswer) | function | ×1 | ×0 | The typed answer of an explainer, else the last JSON block of its report; throws an Error naming the fault. | `packages/memory-store/ts/exploration/explainer.ts:109-111` |
| [`waitingForExplanation`](#interface-waitingForExplanation) | function | ×1 | ×0 | Those of the reported `findings` that wait for the automatic explainer: critical first, then oldest first sighting. | `packages/memory-store/ts/exploration/explainer.ts:76-81` |

<a id="interface-isClosedByExplainer"></a>

**`isClosedByExplainer`** · `packages/memory-store/ts/exploration/explainer.ts:71-73` · function · ×3 files · ×4 uses

```ts
export function isClosedByExplainer(finding: Finding): boolean
```

Whether an explainer closed it, whatever the reason; false for merged duplicates and once reopened.

<a id="interface-ExplainerRun"></a>

**`ExplainerRun`** · `packages/memory-store/ts/exploration/explainer.ts:23-30` · interface · ×2 files · ×5 uses

```ts
export interface ExplainerRun
```

<a id="interface-ExplanationState"></a>

**`ExplanationState`** · `packages/memory-store/ts/exploration/explainer.ts:51` · type · ×2 files · ×2 uses

```ts
export type ExplanationState
```

<a id="interface-FindingOutcome"></a>

**`FindingOutcome`** · `packages/memory-store/ts/exploration/explainer.ts:34` · type · ×2 files · ×2 uses

```ts
export type FindingOutcome
```

An optional field that is null is the same as one left out.

<a id="interface-explanationState"></a>

**`explanationState`** · `packages/memory-store/ts/exploration/explainer.ts:54-59` · function · ×2 files · ×1 uses

```ts
export function explanationState(finding: Finding, exploration: string): ExplanationState
```

`exploration` is the path of the exploration that holds `finding`: only reported findings wait for an explanation.

<a id="interface-leftToCleanUp"></a>

**`leftToCleanUp`** · `packages/memory-store/ts/exploration/explainer.ts:84-87` · function · ×2 files · ×1 uses

```ts
export function leftToCleanUp(findings: readonly Finding[], since: string): Finding[]
```

Open findings a clean-up requested at `since` has not checked yet; those the user reopened are left out.

<a id="interface-ExplainerDecision"></a>

**`ExplainerDecision`** · `packages/memory-store/ts/exploration/explainer.ts:41-47` · interface · ×1 files · ×1 uses

```ts
export interface ExplainerDecision
```

<a id="interface-ExplainerReport"></a>

**`ExplainerReport`** · `packages/memory-store/ts/exploration/explainer.ts:32` · type · ×1 files · ×0 uses

```ts
export type ExplainerReport
```

<a id="interface-ExplainerRunKind"></a>

**`ExplainerRunKind`** · `packages/memory-store/ts/exploration/explainer.ts:21` · type · ×1 files · ×0 uses

```ts
export type ExplainerRunKind
```

<a id="interface-MAX_CLEANED_TOGETHER"></a>

**`MAX_CLEANED_TOGETHER`** · `packages/memory-store/ts/exploration/explainer.ts:18` · constant · ×1 files · ×0 uses

```ts
export const MAX_CLEANED_TOGETHER
```

How many findings a run of a clean-up gets at most.

<a id="interface-MAX_EXPLAINED_TOGETHER"></a>

**`MAX_EXPLAINED_TOGETHER`** · `packages/memory-store/ts/exploration/explainer.ts:16` · constant · ×1 files · ×0 uses

```ts
export const MAX_EXPLAINED_TOGETHER
```

How many findings an automatic run gets at most.

<a id="interface-UnusedOutcome"></a>

**`UnusedOutcome`** · `packages/memory-store/ts/exploration/explainer.ts:36-39` · interface · ×1 files · ×2 uses

```ts
export interface UnusedOutcome
```

<a id="interface-briefText"></a>

**`briefText`** · `packages/memory-store/ts/exploration/explainer.ts:294-319` · function · ×1 files · ×1 uses

```ts
export function briefText(run: ExplainerRun, findings: readonly Finding[]): string
```

The request of `run` over the `findings` of its log, without the form of the answer; throws `not_found` for an unknown finding.

<a id="interface-checkedOutcomes"></a>

**`checkedOutcomes`** · `packages/memory-store/ts/exploration/explainer.ts:114-120` · function · ×1 files · ×1 uses

```ts
export function checkedOutcomes(report: unknown): ExplainerReport
```

`report` without unknown fields; throws `invalid` saying what does not fit the contract.

<a id="interface-decideExplainerReport"></a>

**`decideExplainerReport`** · `packages/memory-store/ts/exploration/explainer.ts:123-179` · function · ×1 files · ×1 uses

```ts
export function decideExplainerReport(
  run: ExplainerRun,
  outcomes: readonly FindingOutcome[],
  findings: readonly Finding[],
  by: string,
  date: string,
): ExplainerDecision
```

What the `outcomes` of the run `by` do at `date` to the `findings` held.

<a id="interface-failureChanges"></a>

**`failureChanges`** · `packages/memory-store/ts/exploration/explainer.ts:284-287` · function · ×1 files · ×1 uses

```ts
export function failureChanges(run: ExplainerRun, reason: string, findings: readonly Finding[], date: string): FindingChange[]
```

One more failure for each finding of `run` that is still without an explanation.

<a id="interface-hasExplanationFailed"></a>

**`hasExplanationFailed`** · `packages/memory-store/ts/exploration/explainer.ts:66-68` · function · ×1 files · ×1 uses

```ts
export function hasExplanationFailed(finding: Finding): boolean
```

Whether explainers have given up on a finding that still needs an explanation.

<a id="interface-readExplainerAnswer"></a>

**`readExplainerAnswer`** · `packages/memory-store/ts/exploration/explainer.ts:109-111` · function · ×1 files · ×0 uses

```ts
export function readExplainerAnswer(given: AgentAnswer): ExplainerReport
```

The typed answer of an explainer, else the last JSON block of its report; throws an Error naming the fault.

<a id="interface-waitingForExplanation"></a>

**`waitingForExplanation`** · `packages/memory-store/ts/exploration/explainer.ts:76-81` · function · ×1 files · ×0 uses

```ts
export function waitingForExplanation(findings: readonly Finding[]): Finding[]
```

Those of the reported `findings` that wait for the automatic explainer: critical first, then oldest first sighting.
