# `packages/memory-store/ts/exploration/reported.ts`

Decides what a finding reported during other work does to those already held, and which findings are outdated.

Consumes:
- The finding records
- Git, for comparing evidence files with HEAD

Provides:
- The decision to store a report, count it as a sighting or keep a dismissed finding closed, and the answer the agent gets
- Numbers per category and the set of outdated findings

Facts:
- A finding of status `duplicate` stands for its original when a report repeats it, and counts nowhere in the category numbers
- The first sighting is written with the report, because the log's `at` moves with every edit
- Outdated compares file contents, not ancestry, because the factory squashes commits on landing; a file in neither tree does not make a finding outdated
- A repeat of a fixed finding is stored as new

## Directory

- [`packages/memory-store/ts/exploration/`](../exploration.md)

## Imports

- [`packages/memory-store/ts/exploration/records.ts`](records.ts.md)
- [`packages/memory-store/ts/exploration/report-tool.ts`](report-tool.ts.md)
- [`packages/memory-store/ts/plugin-kit.ts`](../plugin-kit.ts.md)

## Imported by

- [`packages/memory-store/ts/exploration/explainer.ts`](explainer.ts.md)
- [`packages/memory-store/ts/exploration/index.ts`](index.ts.md)
- [`packages/memory-store/ts/exploration/panel.ts`](panel.ts.md)
- [`packages/memory-store/ts/exploration/report.ts`](report.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`REPORTED_EXPLORATION`](#interface-REPORTED_EXPLORATION) | constant | ×4 | ×6 | The name of the exploration that holds a repository's reported findings. | `packages/memory-store/ts/exploration/reported.ts:17` |
| [`CategoryNumbers`](#interface-CategoryNumbers) | interface | ×2 | ×1 |  | `packages/memory-store/ts/exploration/reported.ts:51-58` |
| [`ReportSource`](#interface-ReportSource) | interface | ×2 | ×3 | Where a report comes from; set by the tool, never by the agent. | `packages/memory-store/ts/exploration/reported.ts:20-29` |
| [`categoryNumbers`](#interface-categoryNumbers) | function | ×2 | ×1 | The numbers of each category; findings of status `duplicate` count nowhere. | `packages/memory-store/ts/exploration/reported.ts:126-137` |
| [`outdatedFindings`](#interface-outdatedFindings) | function | ×2 | ×1 | Ids of the findings one of whose evidence files differs between the finding's `commit` and HEAD of `repositoryDir`, or… | `packages/memory-store/ts/exploration/reported.ts:145-157` |
| [`FindingChange`](#interface-FindingChange) | type | ×1 | ×4 |  | `packages/memory-store/ts/exploration/reported.ts:60` |
| [`ImportedFinding`](#interface-ImportedFinding) | interface | ×1 | ×1 |  | `packages/memory-store/ts/exploration/reported.ts:39-49` |
| [`ReportDecision`](#interface-ReportDecision) | type | ×1 | ×1 | An outcome before it is written: the change to append instead of the finding it leaves. | `packages/memory-store/ts/exploration/reported.ts:64-67` |
| [`ReportOutcome`](#interface-ReportOutcome) | type | ×1 | ×1 |  | `packages/memory-store/ts/exploration/reported.ts:31-37` |
| [`decideReport`](#interface-decideReport) | function | ×1 | ×1 | What `report`, seen at `date`, does to the `findings` held. | `packages/memory-store/ts/exploration/reported.ts:70-94` |
| [`importChange`](#interface-importChange) | function | ×1 | ×1 | The add of an import, first seen at its original date. | `packages/memory-store/ts/exploration/reported.ts:121-123` |
| [`isOpen`](#interface-isOpen) | function | ×1 | ×1 | Whether a finding that is no duplicate is neither resolved nor rejected. | `packages/memory-store/ts/exploration/reported.ts:221-223` |
| [`newImports`](#interface-newImports) | function | ×1 | ×1 | Those of `imports` whose source record neither `findings` nor an earlier one of `imports` stands for. | `packages/memory-store/ts/exploration/reported.ts:109-118` |
| [`reportAnswer`](#interface-reportAnswer) | function | ×1 | ×0 | The text the reporting agent gets: names the same-place findings (id and title), or the reason of a dismissal. | `packages/memory-store/ts/exploration/reported.ts:97-106` |
| [`stateOf`](#interface-stateOf) | function | ×1 | ×1 | What became of a finding that is no duplicate; a resolution says more than its verdict. | `packages/memory-store/ts/exploration/reported.ts:214-218` |

<a id="interface-REPORTED_EXPLORATION"></a>

**`REPORTED_EXPLORATION`** · `packages/memory-store/ts/exploration/reported.ts:17` · constant · ×4 files · ×6 uses

```ts
export const REPORTED_EXPLORATION
```

The name of the exploration that holds a repository's reported findings.

<a id="interface-CategoryNumbers"></a>

**`CategoryNumbers`** · `packages/memory-store/ts/exploration/reported.ts:51-58` · interface · ×2 files · ×1 uses

```ts
export interface CategoryNumbers
```

<a id="interface-ReportSource"></a>

**`ReportSource`** · `packages/memory-store/ts/exploration/reported.ts:20-29` · interface · ×2 files · ×3 uses

```ts
export interface ReportSource
```

Where a report comes from; set by the tool, never by the agent.

<a id="interface-categoryNumbers"></a>

**`categoryNumbers`** · `packages/memory-store/ts/exploration/reported.ts:126-137` · function · ×2 files · ×1 uses

```ts
export function categoryNumbers(findings: readonly Finding[]): Record<string, CategoryNumbers>
```

The numbers of each category; findings of status `duplicate` count nowhere.

<a id="interface-outdatedFindings"></a>

**`outdatedFindings`** · `packages/memory-store/ts/exploration/reported.ts:145-157` · function · ×2 files · ×1 uses

```ts
export async function outdatedFindings(findings: readonly Finding[], repositoryDir: string): Promise<Set<string>>
```

Ids of the findings one of whose evidence files differs between the finding's `commit` and HEAD of `repositoryDir`, or is gone.

- A finding without files or without a commit is never outdated, one whose commit git no longer has is
- A file in neither tree, such as an ignored one, does not make its finding outdated

<a id="interface-FindingChange"></a>

**`FindingChange`** · `packages/memory-store/ts/exploration/reported.ts:60` · type · ×1 files · ×4 uses

```ts
export type FindingChange
```

<a id="interface-ImportedFinding"></a>

**`ImportedFinding`** · `packages/memory-store/ts/exploration/reported.ts:39-49` · interface · ×1 files · ×1 uses

```ts
export interface ImportedFinding extends FindingReport
```

<a id="interface-ReportDecision"></a>

**`ReportDecision`** · `packages/memory-store/ts/exploration/reported.ts:64-67` · type · ×1 files · ×1 uses

```ts
export type ReportDecision
```

An outcome before it is written: the change to append instead of the finding it leaves.

<a id="interface-ReportOutcome"></a>

**`ReportOutcome`** · `packages/memory-store/ts/exploration/reported.ts:31-37` · type · ×1 files · ×1 uses

```ts
export type ReportOutcome
```

<a id="interface-decideReport"></a>

**`decideReport`** · `packages/memory-store/ts/exploration/reported.ts:70-94` · function · ×1 files · ×1 uses

```ts
export function decideReport(report: FindingReport, source: ReportSource, findings: readonly Finding[], date: string): ReportDecision
```

What `report`, seen at `date`, does to the `findings` held.

<a id="interface-importChange"></a>

**`importChange`** · `packages/memory-store/ts/exploration/reported.ts:121-123` · function · ×1 files · ×1 uses

```ts
export function importChange(imported: ImportedFinding): FindingChange
```

The add of an import, first seen at its original date.

<a id="interface-isOpen"></a>

**`isOpen`** · `packages/memory-store/ts/exploration/reported.ts:221-223` · function · ×1 files · ×1 uses

```ts
export function isOpen(finding: Finding): boolean
```

Whether a finding that is no duplicate is neither resolved nor rejected.

<a id="interface-newImports"></a>

**`newImports`** · `packages/memory-store/ts/exploration/reported.ts:109-118` · function · ×1 files · ×1 uses

```ts
export function newImports(imports: readonly ImportedFinding[], findings: readonly Finding[]): ImportedFinding[]
```

Those of `imports` whose source record neither `findings` nor an earlier one of `imports` stands for.

<a id="interface-reportAnswer"></a>

**`reportAnswer`** · `packages/memory-store/ts/exploration/reported.ts:97-106` · function · ×1 files · ×0 uses

```ts
export function reportAnswer(outcome: ReportOutcome): string
```

The text the reporting agent gets: names the same-place findings (id and title), or the reason of a dismissal.

<a id="interface-stateOf"></a>

**`stateOf`** · `packages/memory-store/ts/exploration/reported.ts:214-218` · function · ×1 files · ×1 uses

```ts
export function stateOf({ resolution, status }: Finding): FindingState
```

What became of a finding that is no duplicate; a resolution says more than its verdict.
