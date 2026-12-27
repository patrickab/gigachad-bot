# `packages/memory-store/ts/exploration/report-tool.ts`

Defines the `report_finding` tool: its categories, parameter schema and the checks of a call's arguments.

Consumes:
- A repository's own finding categories

Provides:
- A checked report: category, impact, title, problem and at least one evidence entry, a repository-relative file with line or a command
- An `invalid` error naming what is missing or allowed, for the agent to correct its call

## Directory

- [`packages/memory-store/ts/exploration/`](../exploration.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../plugin-kit.ts.md)

## Imported by

- [`packages/memory-store/ts/exploration/explainer.ts`](explainer.ts.md)
- [`packages/memory-store/ts/exploration/index.ts`](index.ts.md)
- [`packages/memory-store/ts/exploration/panel.ts`](panel.ts.md)
- [`packages/memory-store/ts/exploration/records.ts`](records.ts.md)
- [`packages/memory-store/ts/exploration/report.ts`](report.ts.md)
- [`packages/memory-store/ts/exploration/reported.ts`](reported.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Evidence`](#interface-Evidence) | type | ×6 | ×13 |  | `packages/memory-store/ts/exploration/report-tool.ts:20` |
| [`IMPACTS`](#interface-IMPACTS) | constant | ×6 | ×16 | From the highest impact to the lowest. | `packages/memory-store/ts/exploration/report-tool.ts:18` |
| [`FindingReport`](#interface-FindingReport) | interface | ×3 | ×10 |  | `packages/memory-store/ts/exploration/report-tool.ts:22-28` |
| [`checkedEvidence`](#interface-checkedEvidence) | function | ×2 | ×2 | One entry in one of the two forms; a blank input or output and unknown keys are left out. | `packages/memory-store/ts/exploration/report-tool.ts:138-145` |
| [`EVIDENCE_FORMS`](#interface-EVIDENCE_FORMS) | constant | ×1 | ×4 |  | `packages/memory-store/ts/exploration/report-tool.ts:51` |
| [`DEFAULT_CATEGORIES`](#interface-DEFAULT_CATEGORIES) | constant | ×0 | ×0 |  | `packages/memory-store/ts/exploration/report-tool.ts:30-34` |
| [`FACTORY_CATEGORIES`](#interface-FACTORY_CATEGORIES) | constant | ×0 | ×0 |  | `packages/memory-store/ts/exploration/report-tool.ts:36-39` |
| [`FindingCategories`](#interface-FindingCategories) | type | ×0 | ×0 | Category name to the one sentence that says what belongs to it. | `packages/memory-store/ts/exploration/report-tool.ts:15` |
| [`REPORT_FINDING_TOOL`](#interface-REPORT_FINDING_TOOL) | constant | ×0 | ×0 |  | `packages/memory-store/ts/exploration/report-tool.ts:41` |
| [`checkedCategories`](#interface-checkedCategories) | function | ×0 | ×0 | `declared`, the value of a repository's key `categories_findings`, as categories; the error starts with `place`. | `packages/memory-store/ts/exploration/report-tool.ts:54-61` |
| [`checkedReport`](#interface-checkedReport) | function | ×0 | ×0 | The checked report of a call; the error says what is missing or allowed. | `packages/memory-store/ts/exploration/report-tool.ts:123-135` |
| [`findingCategories`](#interface-findingCategories) | function | ×0 | ×0 | The categories one agent gets. | `packages/memory-store/ts/exploration/report-tool.ts:69-85` |
| [`reportFindingSpec`](#interface-reportFindingSpec) | function | ×0 | ×0 | The tool as one agent is shown it, with its categories. | `packages/memory-store/ts/exploration/report-tool.ts:88-120` |

<a id="interface-Evidence"></a>

**`Evidence`** · `packages/memory-store/ts/exploration/report-tool.ts:20` · type · ×6 files · ×13 uses

```ts
export type Evidence
```

<a id="interface-IMPACTS"></a>

**`IMPACTS`** · `packages/memory-store/ts/exploration/report-tool.ts:18` · constant · ×6 files · ×16 uses

```ts
export const IMPACTS
```

From the highest impact to the lowest.

<a id="interface-FindingReport"></a>

**`FindingReport`** · `packages/memory-store/ts/exploration/report-tool.ts:22-28` · interface · ×3 files · ×10 uses

```ts
export interface FindingReport
```

<a id="interface-checkedEvidence"></a>

**`checkedEvidence`** · `packages/memory-store/ts/exploration/report-tool.ts:138-145` · function · ×2 files · ×2 uses

```ts
export function checkedEvidence(entry: unknown): Evidence
```

One entry in one of the two forms; a blank input or output and unknown keys are left out.

<a id="interface-EVIDENCE_FORMS"></a>

**`EVIDENCE_FORMS`** · `packages/memory-store/ts/exploration/report-tool.ts:51` · constant · ×1 files · ×4 uses

```ts
export const EVIDENCE_FORMS
```

<a id="interface-DEFAULT_CATEGORIES"></a>

**`DEFAULT_CATEGORIES`** · `packages/memory-store/ts/exploration/report-tool.ts:30-34` · constant · ×0 files · ×0 uses

```ts
export const DEFAULT_CATEGORIES: FindingCategories
```

<a id="interface-FACTORY_CATEGORIES"></a>

**`FACTORY_CATEGORIES`** · `packages/memory-store/ts/exploration/report-tool.ts:36-39` · constant · ×0 files · ×0 uses

```ts
export const FACTORY_CATEGORIES: FindingCategories
```

<a id="interface-FindingCategories"></a>

**`FindingCategories`** · `packages/memory-store/ts/exploration/report-tool.ts:15` · type · ×0 files · ×0 uses

```ts
export type FindingCategories
```

Category name to the one sentence that says what belongs to it.

<a id="interface-REPORT_FINDING_TOOL"></a>

**`REPORT_FINDING_TOOL`** · `packages/memory-store/ts/exploration/report-tool.ts:41` · constant · ×0 files · ×0 uses

```ts
export const REPORT_FINDING_TOOL
```

<a id="interface-checkedCategories"></a>

**`checkedCategories`** · `packages/memory-store/ts/exploration/report-tool.ts:54-61` · function · ×0 files · ×0 uses

```ts
export function checkedCategories(declared: unknown, place: string): FindingCategories
```

`declared`, the value of a repository's key `categories_findings`, as categories; the error starts with `place`.

<a id="interface-checkedReport"></a>

**`checkedReport`** · `packages/memory-store/ts/exploration/report-tool.ts:123-135` · function · ×0 files · ×0 uses

```ts
export function checkedReport(input: Record<string, unknown>, categories: FindingCategories): FindingReport
```

The checked report of a call; the error says what is missing or allowed.

<a id="interface-findingCategories"></a>

**`findingCategories`** · `packages/memory-store/ts/exploration/report-tool.ts:69-85` · function · ×0 files · ×0 uses

```ts
export function findingCategories(input: {
  repository?: FindingCategories;
  additional?: FindingCategories;
  isFactoryAgent: boolean;
}): FindingCategories
```

The categories one agent gets.

- `repository` replaces all defaults, friction and wish included
- `additional`, a role's categories, adds to either and must not repeat a name

<a id="interface-reportFindingSpec"></a>

**`reportFindingSpec`** · `packages/memory-store/ts/exploration/report-tool.ts:88-120` · function · ×0 files · ×0 uses

```ts
export function reportFindingSpec(categories: FindingCategories): { name: string; description: string; parameters: object }
```

The tool as one agent is shown it, with its categories.
