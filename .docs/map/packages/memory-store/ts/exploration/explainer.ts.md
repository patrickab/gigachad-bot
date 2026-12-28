# `packages/memory-store/ts/exploration/explainer.ts`

Words the request to the explainer agent, reads its answer and decides what that does to the findings.

Consumes:
- The finding records and their value readers

Provides:
- The explainer's answer is the last fenced `json` block of its text, checked field by field; anything else throws `invalid`
- Which findings wait for an explanation; after two failures a finding is no longer waiting

Facts:
- One malformed value in the JSON block loses every outcome of the run; a well-formed outcome that cannot be applied (unknown id, missing rating) is left out alone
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
| [`isClosedByExplainer`](#interface-isClosedByExplainer) | function | ×3 | ×4 | Whether an explainer closed it, whatever the reason; false for merged duplicates and once reopened. | `packages/memory-store/ts/exploration/explainer.ts:86-88` |
| [`ExplainerRun`](#interface-ExplainerRun) | interface | ×2 | ×5 |  | `packages/memory-store/ts/exploration/explainer.ts:22-29` |
| [`ExplanationState`](#interface-ExplanationState) | type | ×2 | ×2 |  | `packages/memory-store/ts/exploration/explainer.ts:66` |
| [`FindingOutcome`](#interface-FindingOutcome) | type | ×2 | ×2 |  | `packages/memory-store/ts/exploration/explainer.ts:45` |
| [`explanationState`](#interface-explanationState) | function | ×2 | ×1 | `exploration` is the path of the exploration that holds `finding`: only reported findings wait for an explanation. | `packages/memory-store/ts/exploration/explainer.ts:69-74` |
| [`leftToCleanUp`](#interface-leftToCleanUp) | function | ×2 | ×1 | Open findings a clean-up requested at `since` has not checked yet; those the user reopened are left out. | `packages/memory-store/ts/exploration/explainer.ts:99-102` |
| [`ExplainerDecision`](#interface-ExplainerDecision) | interface | ×1 | ×1 |  | `packages/memory-store/ts/exploration/explainer.ts:56-62` |
| [`ExplainerReport`](#interface-ExplainerReport) | interface | ×1 | ×0 |  | `packages/memory-store/ts/exploration/explainer.ts:47-49` |
| [`ExplainerRunKind`](#interface-ExplainerRunKind) | type | ×1 | ×0 |  | `packages/memory-store/ts/exploration/explainer.ts:20` |
| [`MAX_CLEANED_TOGETHER`](#interface-MAX_CLEANED_TOGETHER) | constant | ×1 | ×0 | How many findings a run of a clean-up gets at most. | `packages/memory-store/ts/exploration/explainer.ts:17` |
| [`MAX_EXPLAINED_TOGETHER`](#interface-MAX_EXPLAINED_TOGETHER) | constant | ×1 | ×0 | How many findings an automatic run gets at most. | `packages/memory-store/ts/exploration/explainer.ts:15` |
| [`UnusedOutcome`](#interface-UnusedOutcome) | interface | ×1 | ×2 |  | `packages/memory-store/ts/exploration/explainer.ts:51-54` |
| [`briefText`](#interface-briefText) | function | ×1 | ×1 | The whole request of `run` over the `findings` of its log; throws `not_found` for a finding the log does not hold. | `packages/memory-store/ts/exploration/explainer.ts:330-356` |
| [`checkedOutcomes`](#interface-checkedOutcomes) | function | ×1 | ×1 | `report` without unknown fields; throws `invalid` naming the place of the first wrong value. | `packages/memory-store/ts/exploration/explainer.ts:143-145` |
| [`decideExplainerReport`](#interface-decideExplainerReport) | function | ×1 | ×1 | What the `outcomes` of the run `by` do at `date` to the `findings` held. | `packages/memory-store/ts/exploration/explainer.ts:168-224` |
| [`failureChanges`](#interface-failureChanges) | function | ×1 | ×1 | One more failure for each finding of `run` that is still without an explanation. | `packages/memory-store/ts/exploration/explainer.ts:322-325` |
| [`hasExplanationFailed`](#interface-hasExplanationFailed) | function | ×1 | ×1 | Whether explainers have given up on a finding that still needs an explanation. | `packages/memory-store/ts/exploration/explainer.ts:81-83` |
| [`parseExplainerReport`](#interface-parseExplainerReport) | function | ×1 | ×0 | Reads the last JSON block of an agent's answer; throws `invalid` saying what is wrong. | `packages/memory-store/ts/exploration/explainer.ts:125-127` |
| [`waitingForExplanation`](#interface-waitingForExplanation) | function | ×1 | ×0 | Those of the reported `findings` that wait for the automatic explainer: critical first, then oldest first sighting. | `packages/memory-store/ts/exploration/explainer.ts:91-96` |

<a id="interface-isClosedByExplainer"></a>

**`isClosedByExplainer`** · `packages/memory-store/ts/exploration/explainer.ts:86-88` · function · ×3 files · ×4 uses

```ts
export function isClosedByExplainer(finding: Finding): boolean
```

Whether an explainer closed it, whatever the reason; false for merged duplicates and once reopened.

<a id="interface-ExplainerRun"></a>

**`ExplainerRun`** · `packages/memory-store/ts/exploration/explainer.ts:22-29` · interface · ×2 files · ×5 uses

```ts
export interface ExplainerRun
```

<a id="interface-ExplanationState"></a>

**`ExplanationState`** · `packages/memory-store/ts/exploration/explainer.ts:66` · type · ×2 files · ×2 uses

```ts
export type ExplanationState
```

<a id="interface-FindingOutcome"></a>

**`FindingOutcome`** · `packages/memory-store/ts/exploration/explainer.ts:45` · type · ×2 files · ×2 uses

```ts
export type FindingOutcome
```

<a id="interface-explanationState"></a>

**`explanationState`** · `packages/memory-store/ts/exploration/explainer.ts:69-74` · function · ×2 files · ×1 uses

```ts
export function explanationState(finding: Finding, exploration: string): ExplanationState
```

`exploration` is the path of the exploration that holds `finding`: only reported findings wait for an explanation.

<a id="interface-leftToCleanUp"></a>

**`leftToCleanUp`** · `packages/memory-store/ts/exploration/explainer.ts:99-102` · function · ×2 files · ×1 uses

```ts
export function leftToCleanUp(findings: readonly Finding[], since: string): Finding[]
```

Open findings a clean-up requested at `since` has not checked yet; those the user reopened are left out.

<a id="interface-ExplainerDecision"></a>

**`ExplainerDecision`** · `packages/memory-store/ts/exploration/explainer.ts:56-62` · interface · ×1 files · ×1 uses

```ts
export interface ExplainerDecision
```

<a id="interface-ExplainerReport"></a>

**`ExplainerReport`** · `packages/memory-store/ts/exploration/explainer.ts:47-49` · interface · ×1 files · ×0 uses

```ts
export interface ExplainerReport
```

<a id="interface-ExplainerRunKind"></a>

**`ExplainerRunKind`** · `packages/memory-store/ts/exploration/explainer.ts:20` · type · ×1 files · ×0 uses

```ts
export type ExplainerRunKind
```

<a id="interface-MAX_CLEANED_TOGETHER"></a>

**`MAX_CLEANED_TOGETHER`** · `packages/memory-store/ts/exploration/explainer.ts:17` · constant · ×1 files · ×0 uses

```ts
export const MAX_CLEANED_TOGETHER
```

How many findings a run of a clean-up gets at most.

<a id="interface-MAX_EXPLAINED_TOGETHER"></a>

**`MAX_EXPLAINED_TOGETHER`** · `packages/memory-store/ts/exploration/explainer.ts:15` · constant · ×1 files · ×0 uses

```ts
export const MAX_EXPLAINED_TOGETHER
```

How many findings an automatic run gets at most.

<a id="interface-UnusedOutcome"></a>

**`UnusedOutcome`** · `packages/memory-store/ts/exploration/explainer.ts:51-54` · interface · ×1 files · ×2 uses

```ts
export interface UnusedOutcome
```

<a id="interface-briefText"></a>

**`briefText`** · `packages/memory-store/ts/exploration/explainer.ts:330-356` · function · ×1 files · ×1 uses

```ts
export function briefText(run: ExplainerRun, findings: readonly Finding[]): string
```

The whole request of `run` over the `findings` of its log; throws `not_found` for a finding the log does not hold.

<a id="interface-checkedOutcomes"></a>

**`checkedOutcomes`** · `packages/memory-store/ts/exploration/explainer.ts:143-145` · function · ×1 files · ×1 uses

```ts
export function checkedOutcomes(report: unknown): ExplainerReport
```

`report` without unknown fields; throws `invalid` naming the place of the first wrong value.

<a id="interface-decideExplainerReport"></a>

**`decideExplainerReport`** · `packages/memory-store/ts/exploration/explainer.ts:168-224` · function · ×1 files · ×1 uses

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

**`failureChanges`** · `packages/memory-store/ts/exploration/explainer.ts:322-325` · function · ×1 files · ×1 uses

```ts
export function failureChanges(run: ExplainerRun, reason: string, findings: readonly Finding[], date: string): FindingChange[]
```

One more failure for each finding of `run` that is still without an explanation.

<a id="interface-hasExplanationFailed"></a>

**`hasExplanationFailed`** · `packages/memory-store/ts/exploration/explainer.ts:81-83` · function · ×1 files · ×1 uses

```ts
export function hasExplanationFailed(finding: Finding): boolean
```

Whether explainers have given up on a finding that still needs an explanation.

<a id="interface-parseExplainerReport"></a>

**`parseExplainerReport`** · `packages/memory-store/ts/exploration/explainer.ts:125-127` · function · ×1 files · ×0 uses

```ts
export function parseExplainerReport(answer: string): ExplainerReport
```

Reads the last JSON block of an agent's answer; throws `invalid` saying what is wrong.

<a id="interface-waitingForExplanation"></a>

**`waitingForExplanation`** · `packages/memory-store/ts/exploration/explainer.ts:91-96` · function · ×1 files · ×0 uses

```ts
export function waitingForExplanation(findings: readonly Finding[]): Finding[]
```

Those of the reported `findings` that wait for the automatic explainer: critical first, then oldest first sighting.
