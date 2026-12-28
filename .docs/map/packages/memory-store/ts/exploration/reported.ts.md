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

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`REPORTED_EXPLORATION`](#interface-REPORTED_EXPLORATION) | constant | ×3 | ×4 | The name of the exploration that holds a repository's reported findings. | `packages/memory-store/ts/exploration/reported.ts:11` |
| [`CategoryNumbers`](#interface-CategoryNumbers) | interface | ×2 | ×1 |  | `packages/memory-store/ts/exploration/reported.ts:45-52` |
| [`ReportSource`](#interface-ReportSource) | interface | ×2 | ×3 | Where a report comes from, set by the program that takes it, never by the agent. | `packages/memory-store/ts/exploration/reported.ts:14-23` |
| [`categoryNumbers`](#interface-categoryNumbers) | function | ×2 | ×1 | The numbers of each category; findings of status `duplicate` count nowhere. | `packages/memory-store/ts/exploration/reported.ts:118-129` |
| [`outdatedFindings`](#interface-outdatedFindings) | function | ×2 | ×2 | Those of `findings` with an evidence file that changed or went between the finding's `commit` and HEAD of… | `packages/memory-store/ts/exploration/reported.ts:135-148` |
| [`FindingChange`](#interface-FindingChange) | type | ×1 | ×4 |  | `packages/memory-store/ts/exploration/reported.ts:54` |
| [`ImportedFinding`](#interface-ImportedFinding) | interface | ×1 | ×1 |  | `packages/memory-store/ts/exploration/reported.ts:33-43` |
| [`ReportDecision`](#interface-ReportDecision) | type | ×1 | ×1 |  | `packages/memory-store/ts/exploration/reported.ts:57-60` |
| [`ReportOutcome`](#interface-ReportOutcome) | type | ×1 | ×1 |  | `packages/memory-store/ts/exploration/reported.ts:25-31` |
| [`decideReport`](#interface-decideReport) | function | ×1 | ×1 | What `report`, seen at `date`, does to the `findings` held. | `packages/memory-store/ts/exploration/reported.ts:63-87` |
| [`importChange`](#interface-importChange) | function | ×1 | ×1 |  | `packages/memory-store/ts/exploration/reported.ts:113-115` |
| [`isOpen`](#interface-isOpen) | function | ×1 | ×1 | Whether a finding that is no duplicate is neither resolved nor rejected. | `packages/memory-store/ts/exploration/reported.ts:211-213` |
| [`newImports`](#interface-newImports) | function | ×1 | ×1 | Those of `imports` whose source record is neither among `findings` nor earlier in `imports`. | `packages/memory-store/ts/exploration/reported.ts:102-111` |
| [`reportAnswer`](#interface-reportAnswer) | function | ×1 | ×0 | The text the reporting agent gets. | `packages/memory-store/ts/exploration/reported.ts:90-99` |
| [`stateOf`](#interface-stateOf) | function | ×1 | ×1 | What became of a finding that is no duplicate; a resolution says more than its verdict. | `packages/memory-store/ts/exploration/reported.ts:204-208` |

<a id="interface-REPORTED_EXPLORATION"></a>

**`REPORTED_EXPLORATION`** · `packages/memory-store/ts/exploration/reported.ts:11` · constant · ×3 files · ×4 uses

```ts
export const REPORTED_EXPLORATION
```

The name of the exploration that holds a repository's reported findings.

<a id="interface-CategoryNumbers"></a>

**`CategoryNumbers`** · `packages/memory-store/ts/exploration/reported.ts:45-52` · interface · ×2 files · ×1 uses

```ts
export interface CategoryNumbers
```

<a id="interface-ReportSource"></a>

**`ReportSource`** · `packages/memory-store/ts/exploration/reported.ts:14-23` · interface · ×2 files · ×3 uses

```ts
export interface ReportSource
```

Where a report comes from, set by the program that takes it, never by the agent.

<a id="interface-categoryNumbers"></a>

**`categoryNumbers`** · `packages/memory-store/ts/exploration/reported.ts:118-129` · function · ×2 files · ×1 uses

```ts
export function categoryNumbers(findings: readonly Finding[]): Record<string, CategoryNumbers>
```

The numbers of each category; findings of status `duplicate` count nowhere.

<a id="interface-outdatedFindings"></a>

**`outdatedFindings`** · `packages/memory-store/ts/exploration/reported.ts:135-148` · function · ×2 files · ×2 uses

```ts
export async function outdatedFindings(findings: readonly Finding[], repositoryDir: string): Promise<Set<Finding>>
```

Those of `findings` with an evidence file that changed or went between the finding's `commit` and HEAD of `repositoryDir`,
or whose commit git no longer has. One without files or without a commit is never outdated.

<a id="interface-FindingChange"></a>

**`FindingChange`** · `packages/memory-store/ts/exploration/reported.ts:54` · type · ×1 files · ×4 uses

```ts
export type FindingChange
```

<a id="interface-ImportedFinding"></a>

**`ImportedFinding`** · `packages/memory-store/ts/exploration/reported.ts:33-43` · interface · ×1 files · ×1 uses

```ts
export interface ImportedFinding extends FindingReport
```

<a id="interface-ReportDecision"></a>

**`ReportDecision`** · `packages/memory-store/ts/exploration/reported.ts:57-60` · type · ×1 files · ×1 uses

```ts
export type ReportDecision
```

<a id="interface-ReportOutcome"></a>

**`ReportOutcome`** · `packages/memory-store/ts/exploration/reported.ts:25-31` · type · ×1 files · ×1 uses

```ts
export type ReportOutcome
```

<a id="interface-decideReport"></a>

**`decideReport`** · `packages/memory-store/ts/exploration/reported.ts:63-87` · function · ×1 files · ×1 uses

```ts
export function decideReport(report: FindingReport, source: ReportSource, findings: readonly Finding[], date: string): ReportDecision
```

What `report`, seen at `date`, does to the `findings` held.

<a id="interface-importChange"></a>

**`importChange`** · `packages/memory-store/ts/exploration/reported.ts:113-115` · function · ×1 files · ×1 uses

```ts
export function importChange(imported: ImportedFinding): FindingChange
```

<a id="interface-isOpen"></a>

**`isOpen`** · `packages/memory-store/ts/exploration/reported.ts:211-213` · function · ×1 files · ×1 uses

```ts
export function isOpen(finding: Finding): boolean
```

Whether a finding that is no duplicate is neither resolved nor rejected.

<a id="interface-newImports"></a>

**`newImports`** · `packages/memory-store/ts/exploration/reported.ts:102-111` · function · ×1 files · ×1 uses

```ts
export function newImports(imports: readonly ImportedFinding[], findings: readonly Finding[]): ImportedFinding[]
```

Those of `imports` whose source record is neither among `findings` nor earlier in `imports`.

<a id="interface-reportAnswer"></a>

**`reportAnswer`** · `packages/memory-store/ts/exploration/reported.ts:90-99` · function · ×1 files · ×0 uses

```ts
export function reportAnswer(outcome: ReportOutcome): string
```

The text the reporting agent gets.

<a id="interface-stateOf"></a>

**`stateOf`** · `packages/memory-store/ts/exploration/reported.ts:204-208` · function · ×1 files · ×1 uses

```ts
export function stateOf({ resolution, status }: Finding): FindingState
```

What became of a finding that is no duplicate; a resolution says more than its verdict.
