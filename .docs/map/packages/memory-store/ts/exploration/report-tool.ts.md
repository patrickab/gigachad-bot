# `packages/memory-store/ts/exploration/report-tool.ts`

Defines the `report_finding` tool: its categories, parameter schema and the checks of a call's arguments.

Consumes:
- A repository's own finding categories

Provides:
- A checked report: category, impact, title, problem and at least one evidence entry, a repository-relative file with line or a command
- An `invalid` error naming what is missing or allowed, for the agent to correct its call

Invariants:
- Listing the tool and checking its calls must use the same categories, else an agent is refused one it was shown
- `checkedEvidence` also checks every entry the findings log stores, so changing it changes what the log accepts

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
| [`Evidence`](#interface-Evidence) | type | ×6 | ×13 |  | `packages/memory-store/ts/exploration/report-tool.ts:15` |
| [`IMPACTS`](#interface-IMPACTS) | constant | ×6 | ×16 | From the highest impact to the lowest. | `packages/memory-store/ts/exploration/report-tool.ts:13` |
| [`FindingReport`](#interface-FindingReport) | interface | ×3 | ×10 |  | `packages/memory-store/ts/exploration/report-tool.ts:17-23` |
| [`checkedEvidence`](#interface-checkedEvidence) | function | ×2 | ×2 | Leaves out a blank input or output and unknown keys; throws `invalid` for an entry in neither form. | `packages/memory-store/ts/exploration/report-tool.ts:127-134` |
| [`EVIDENCE_FORMS`](#interface-EVIDENCE_FORMS) | constant | ×1 | ×4 |  | `packages/memory-store/ts/exploration/report-tool.ts:46` |
| [`DEFAULT_CATEGORIES`](#interface-DEFAULT_CATEGORIES) | constant | ×0 | ×0 |  | `packages/memory-store/ts/exploration/report-tool.ts:25-29` |
| [`FACTORY_CATEGORIES`](#interface-FACTORY_CATEGORIES) | constant | ×0 | ×0 |  | `packages/memory-store/ts/exploration/report-tool.ts:31-34` |
| [`FindingCategories`](#interface-FindingCategories) | type | ×0 | ×0 | Category name -> the one sentence that says what belongs to it. | `packages/memory-store/ts/exploration/report-tool.ts:10` |
| [`REPORT_FINDING_TOOL`](#interface-REPORT_FINDING_TOOL) | constant | ×0 | ×0 |  | `packages/memory-store/ts/exploration/report-tool.ts:36` |
| [`checkedCategories`](#interface-checkedCategories) | function | ×0 | ×0 | `declared`, a repository's `categories_findings`, as categories; the error starts with `place`. | `packages/memory-store/ts/exploration/report-tool.ts:49-56` |
| [`checkedReport`](#interface-checkedReport) | function | ×0 | ×0 | The report of a call, which must be checked with the categories the agent was shown; the error says what is missing or… | `packages/memory-store/ts/exploration/report-tool.ts:112-124` |
| [`findingCategories`](#interface-findingCategories) | function | ×0 | ×0 | The categories one agent gets: `repository` replaces all defaults, `additional` adds to either and must not repeat a… | `packages/memory-store/ts/exploration/report-tool.ts:59-75` |
| [`reportFindingSpec`](#interface-reportFindingSpec) | function | ×0 | ×0 |  | `packages/memory-store/ts/exploration/report-tool.ts:77-109` |

<a id="interface-Evidence"></a>

**`Evidence`** · `packages/memory-store/ts/exploration/report-tool.ts:15` · type · ×6 files · ×13 uses

```ts
export type Evidence
```

<a id="interface-IMPACTS"></a>

**`IMPACTS`** · `packages/memory-store/ts/exploration/report-tool.ts:13` · constant · ×6 files · ×16 uses

```ts
export const IMPACTS
```

From the highest impact to the lowest.

<a id="interface-FindingReport"></a>

**`FindingReport`** · `packages/memory-store/ts/exploration/report-tool.ts:17-23` · interface · ×3 files · ×10 uses

```ts
export interface FindingReport
```

<a id="interface-checkedEvidence"></a>

**`checkedEvidence`** · `packages/memory-store/ts/exploration/report-tool.ts:127-134` · function · ×2 files · ×2 uses

```ts
export function checkedEvidence(entry: unknown): Evidence
```

Leaves out a blank input or output and unknown keys; throws `invalid` for an entry in neither form.

<a id="interface-EVIDENCE_FORMS"></a>

**`EVIDENCE_FORMS`** · `packages/memory-store/ts/exploration/report-tool.ts:46` · constant · ×1 files · ×4 uses

```ts
export const EVIDENCE_FORMS
```

<a id="interface-DEFAULT_CATEGORIES"></a>

**`DEFAULT_CATEGORIES`** · `packages/memory-store/ts/exploration/report-tool.ts:25-29` · constant · ×0 files · ×0 uses

```ts
export const DEFAULT_CATEGORIES: FindingCategories
```

<a id="interface-FACTORY_CATEGORIES"></a>

**`FACTORY_CATEGORIES`** · `packages/memory-store/ts/exploration/report-tool.ts:31-34` · constant · ×0 files · ×0 uses

```ts
export const FACTORY_CATEGORIES: FindingCategories
```

<a id="interface-FindingCategories"></a>

**`FindingCategories`** · `packages/memory-store/ts/exploration/report-tool.ts:10` · type · ×0 files · ×0 uses

```ts
export type FindingCategories
```

Category name -> the one sentence that says what belongs to it.

<a id="interface-REPORT_FINDING_TOOL"></a>

**`REPORT_FINDING_TOOL`** · `packages/memory-store/ts/exploration/report-tool.ts:36` · constant · ×0 files · ×0 uses

```ts
export const REPORT_FINDING_TOOL
```

<a id="interface-checkedCategories"></a>

**`checkedCategories`** · `packages/memory-store/ts/exploration/report-tool.ts:49-56` · function · ×0 files · ×0 uses

```ts
export function checkedCategories(declared: unknown, place: string): FindingCategories
```

`declared`, a repository's `categories_findings`, as categories; the error starts with `place`.

<a id="interface-checkedReport"></a>

**`checkedReport`** · `packages/memory-store/ts/exploration/report-tool.ts:112-124` · function · ×0 files · ×0 uses

```ts
export function checkedReport(input: Record<string, unknown>, categories: FindingCategories): FindingReport
```

The report of a call, which must be checked with the categories the agent was shown; the error says what is missing or allowed.

<a id="interface-findingCategories"></a>

**`findingCategories`** · `packages/memory-store/ts/exploration/report-tool.ts:59-75` · function · ×0 files · ×0 uses

```ts
export function findingCategories(input: {
  repository?: FindingCategories;
  additional?: FindingCategories;
  isFactoryAgent: boolean;
}): FindingCategories
```

The categories one agent gets: `repository` replaces all defaults, `additional` adds to either and must not repeat a name.

<a id="interface-reportFindingSpec"></a>

**`reportFindingSpec`** · `packages/memory-store/ts/exploration/report-tool.ts:77-109` · function · ×0 files · ×0 uses

```ts
export function reportFindingSpec(categories: FindingCategories): { name: string; description: string; parameters: object }
```
