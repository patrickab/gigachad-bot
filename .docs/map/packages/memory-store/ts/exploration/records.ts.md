# `packages/memory-store/ts/exploration/records.ts`

Defines what an exploration and a finding consist of, and the rules a finding, its verdict and resolution must keep.

An exploration is one search for problems in a repository, a finding one problem in it, proposed by a finder and settled by a judge or an explainer, an agent that also explains it to a person; a resolution says what became of it afterwards. The field descriptions double as the instructions agents read in the generated tool.

Consumes:
- The log primitive's contract: it runs `validate` on a write and refuses a missing required field itself, while a blank one passes it
- The impacts and the check of one evidence entry from the module that defines the tool `report_finding`

Provides:
- The exploration categories, statuses and resolutions of findings, the categories in the order the report uses
- The one decision whether a finding is resolved: its own resolution, or for a duplicate that of the finding it repeats, through a chain
- Whether that resolution says the problem is gone (fixed or obsolete) and was not dropped on purpose
- Refusals with code `invalid` that name the field and the broken rule
- One shape for every reader: a finding stored in an older format is turned into the present one, with defaults for fields it lacks
- Whether an agent session or chat recorded a finding or saw it again
- What makes two reports the same finding: category, trimmed title and set of evidence places
- Readers of model-written values that refuse a wrong one naming its place, used for an explanation on every write and for an explainer's answer

Invariants:
- Rules for all write paths belong in `validate`, not in a role's schema: a direct write to the log passes no schema
- A status change brings its own reason; back to proposed only an edit that sets `reopened_on` goes
- A confirmation needs gain and complexity, and is refused for a small gain at high complexity unless the finding was reopened
- A duplicate names another finding of the exploration, which is not itself a duplicate when the link is set
- The four resolution fields are set together and emptied together
- An explanation has one to three solutions and recommends one by its index from 0
- A boundary is allowed for category `structure` alone and names at least two different folders
- A write that sets evidence needs at least one entry, except for a finding with `imported_from`, which is unique in the log

Facts:
- An edit of `evidence` has to set `problem` too: a finding in the old format keeps its problem text under the name `evidence`, and the edit replaces it
- `validate` sees raw replayed items, so it turns the item into the present shape itself; the write's `values` lack the fields only the old format has
- A verdict's reason is called `status_reason`, because a log's tool keeps `reason` for the why of a write and does not store it as a field
- The generated tool lists no options for a choice, so each choice's description has to name them
- The original of a duplicate can become a duplicate later; the check runs when the link or status changes, so an impact edit stays possible then
- Evidence is checked only when a write sets it: evidence stored in the old format never met these rules and must not block a verdict
- The log takes any category; which ones are allowed is checked by who reports
- A finding stored without sightings reads as one sighting dated by its `at`, which is the time of its last edit
- `clean_up_requested_on` is missing on an exploration stored before the field existed: explorations get no defaults on reading

## Directory

- [`packages/memory-store/ts/exploration/`](../exploration.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../plugin-kit.ts.md)

## Imported by

- [`packages/memory-store/ts/exploration/index.ts`](index.ts.md)
- [`packages/memory-store/ts/exploration/report.ts`](report.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Exploration`](#interface-Exploration) | type | ×2 | ×4 |  | `packages/memory-store/ts/exploration/records.ts:193` |
| [`FINDING_KINDS`](#interface-FINDING_KINDS) | constant | ×2 | ×2 |  | `packages/memory-store/ts/exploration/records.ts:20` |
| [`Finding`](#interface-Finding) | type | ×2 | ×38 |  | `packages/memory-store/ts/exploration/records.ts:194` |
| [`LEVELS`](#interface-LEVELS) | constant | ×2 | ×3 | How much a change gains and how much complexity it adds, from the most to the least. | `packages/memory-store/ts/exploration/records.ts:26` |
| [`RANKS`](#interface-RANKS) | constant | ×2 | ×4 | From the highest impact to the lowest, the order of the report. | `packages/memory-store/ts/exploration/records.ts:22` |
| [`STATUSES`](#interface-STATUSES) | constant | ×2 | ×1 |  | `packages/memory-store/ts/exploration/records.ts:23` |
| [`isJudgementDue`](#interface-isJudgementDue) | function | ×2 | ×2 | Whether `finding` needs a verdict: it is open, and proposed or a duplicate whose original among `findings` is rejected. | `packages/memory-store/ts/exploration/records.ts:197-202` |
| [`isResolved`](#interface-isResolved) | function | ×2 | ×4 |  | `packages/memory-store/ts/exploration/records.ts:143-145` |
| [`COMPLEXITY_SCALE`](#interface-COMPLEXITY_SCALE) | constant | ×1 | ×0 |  | `packages/memory-store/ts/exploration/records.ts:30` |
| [`EXPLORATION_RECORD`](#interface-EXPLORATION_RECORD) | constant | ×1 | ×5 |  | `packages/memory-store/ts/exploration/records.ts:181-185` |
| [`FINDING_RECORD`](#interface-FINDING_RECORD) | constant | ×1 | ×6 |  | `packages/memory-store/ts/exploration/records.ts:187-191` |
| [`GAIN_SCALE`](#interface-GAIN_SCALE) | constant | ×1 | ×0 | What the levels of a judge's assessment mean: judges never see each other's work, and the overview sorts by them. | `packages/memory-store/ts/exploration/records.ts:29` |
| [`OPEN_RESOLUTION`](#interface-OPEN_RESOLUTION) | constant | ×1 | ×3 | The resolution fields of a finding that has none. | `packages/memory-store/ts/exploration/records.ts:36` |
| [`RESOLUTIONS`](#interface-RESOLUTIONS) | constant | ×1 | ×0 |  | `packages/memory-store/ts/exploration/records.ts:24` |
| [`UNASSESSED`](#interface-UNASSESSED) | constant | ×1 | ×1 | The judge's assessment of a finding that has none. | `packages/memory-store/ts/exploration/records.ts:33` |
| [`isResolvedAsGone`](#interface-isResolvedAsGone) | function | ×1 | ×1 | Whether `finding` is resolved because its problem is gone from the source, not dropped on purpose. | `packages/memory-store/ts/exploration/records.ts:148-151` |
| [`resolvingFinding`](#interface-resolvingFinding) | function | ×1 | ×1 | The finding whose resolution resolves `finding`: itself, or for a duplicate the one it repeats, through a chain of… | `packages/memory-store/ts/exploration/records.ts:136-141` |

<a id="interface-Exploration"></a>

**`Exploration`** · `packages/memory-store/ts/exploration/records.ts:193` · type · ×2 files · ×4 uses

```ts
export type Exploration
```

<a id="interface-FINDING_KINDS"></a>

**`FINDING_KINDS`** · `packages/memory-store/ts/exploration/records.ts:20` · constant · ×2 files · ×2 uses

```ts
export const FINDING_KINDS
```

<a id="interface-Finding"></a>

**`Finding`** · `packages/memory-store/ts/exploration/records.ts:194` · type · ×2 files · ×38 uses

```ts
export type Finding
```

<a id="interface-LEVELS"></a>

**`LEVELS`** · `packages/memory-store/ts/exploration/records.ts:26` · constant · ×2 files · ×3 uses

```ts
export const LEVELS
```

How much a change gains and how much complexity it adds, from the most to the least.

<a id="interface-RANKS"></a>

**`RANKS`** · `packages/memory-store/ts/exploration/records.ts:22` · constant · ×2 files · ×4 uses

```ts
export const RANKS
```

From the highest impact to the lowest, the order of the report.

<a id="interface-STATUSES"></a>

**`STATUSES`** · `packages/memory-store/ts/exploration/records.ts:23` · constant · ×2 files · ×1 uses

```ts
export const STATUSES
```

<a id="interface-isJudgementDue"></a>

**`isJudgementDue`** · `packages/memory-store/ts/exploration/records.ts:197-202` · function · ×2 files · ×2 uses

```ts
export function isJudgementDue(finding: Finding, findings: readonly Finding[]): boolean
```

Whether `finding` needs a verdict: it is open, and proposed or a duplicate whose original among `findings` is rejected.

<a id="interface-isResolved"></a>

**`isResolved`** · `packages/memory-store/ts/exploration/records.ts:143-145` · function · ×2 files · ×4 uses

```ts
export function isResolved(finding: Finding, findings: readonly Finding[]): boolean
```

<a id="interface-COMPLEXITY_SCALE"></a>

**`COMPLEXITY_SCALE`** · `packages/memory-store/ts/exploration/records.ts:30` · constant · ×1 files · ×0 uses

```ts
export const COMPLEXITY_SCALE
```

<a id="interface-EXPLORATION_RECORD"></a>

**`EXPLORATION_RECORD`** · `packages/memory-store/ts/exploration/records.ts:181-185` · constant · ×1 files · ×5 uses

```ts
export const EXPLORATION_RECORD
```

<a id="interface-FINDING_RECORD"></a>

**`FINDING_RECORD`** · `packages/memory-store/ts/exploration/records.ts:187-191` · constant · ×1 files · ×6 uses

```ts
export const FINDING_RECORD
```

<a id="interface-GAIN_SCALE"></a>

**`GAIN_SCALE`** · `packages/memory-store/ts/exploration/records.ts:29` · constant · ×1 files · ×0 uses

```ts
export const GAIN_SCALE
```

What the levels of a judge's assessment mean: judges never see each other's work, and the overview sorts by them.

<a id="interface-OPEN_RESOLUTION"></a>

**`OPEN_RESOLUTION`** · `packages/memory-store/ts/exploration/records.ts:36` · constant · ×1 files · ×3 uses

```ts
export const OPEN_RESOLUTION
```

The resolution fields of a finding that has none.

<a id="interface-RESOLUTIONS"></a>

**`RESOLUTIONS`** · `packages/memory-store/ts/exploration/records.ts:24` · constant · ×1 files · ×0 uses

```ts
export const RESOLUTIONS
```

<a id="interface-UNASSESSED"></a>

**`UNASSESSED`** · `packages/memory-store/ts/exploration/records.ts:33` · constant · ×1 files · ×1 uses

```ts
export const UNASSESSED
```

The judge's assessment of a finding that has none.

<a id="interface-isResolvedAsGone"></a>

**`isResolvedAsGone`** · `packages/memory-store/ts/exploration/records.ts:148-151` · function · ×1 files · ×1 uses

```ts
export function isResolvedAsGone(finding: Finding, findings: readonly Finding[]): boolean
```

Whether `finding` is resolved because its problem is gone from the source, not dropped on purpose.

<a id="interface-resolvingFinding"></a>

**`resolvingFinding`** · `packages/memory-store/ts/exploration/records.ts:136-141` · function · ×1 files · ×1 uses

```ts
export function resolvingFinding(finding: Finding, findings: readonly Finding[]): Finding | undefined
```

The finding whose resolution resolves `finding`: itself, or for a duplicate the one it repeats, through a chain of
duplicates; undefined while `finding` is open.
