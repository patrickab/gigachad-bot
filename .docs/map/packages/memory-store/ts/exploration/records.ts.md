# `packages/memory-store/ts/exploration/records.ts`

Defines what an exploration and a finding consist of, and the rules a finding, its verdict and resolution must keep.

An exploration is one search for problems in a repository, a finding one problem in it, proposed by a finder and settled by an explainer, an agent that also explains it to a person; a resolution says what became of it afterwards. The field descriptions double as the instructions agents read in the generated tool.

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

- [`packages/memory-store/ts/exploration/report-tool.ts`](report-tool.ts.md)
- [`packages/memory-store/ts/plugin-kit.ts`](../plugin-kit.ts.md)

## Imported by

- [`packages/memory-store/ts/exploration/explainer.ts`](explainer.ts.md)
- [`packages/memory-store/ts/exploration/index.ts`](index.ts.md)
- [`packages/memory-store/ts/exploration/panel.ts`](panel.ts.md)
- [`packages/memory-store/ts/exploration/report.ts`](report.ts.md)
- [`packages/memory-store/ts/exploration/reported.ts`](reported.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Finding`](#interface-Finding) | type | ×5 | ×115 |  | `packages/memory-store/ts/exploration/records.ts:390` |
| [`Explanation`](#interface-Explanation) | interface | ×4 | ×5 | A finding in plain words, for a person who does not know the code. | `packages/memory-store/ts/exploration/records.ts:63-73` |
| [`isJudgementDue`](#interface-isJudgementDue) | function | ×4 | ×3 | Whether `finding` needs a verdict: it is open, and proposed or a duplicate whose original among `findings` is rejected. | `packages/memory-store/ts/exploration/records.ts:414-419` |
| [`LEVELS`](#interface-LEVELS) | constant | ×3 | ×7 | How much a change gains and how much complexity it adds, from the most to the least. | `packages/memory-store/ts/exploration/records.ts:36` |
| [`Level`](#interface-Level) | type | ×3 | ×6 |  | `packages/memory-store/ts/exploration/records.ts:38` |
| [`evidencePlace`](#interface-evidencePlace) | function | ×3 | ×4 | Where one entry of evidence points: `file:line` or the command. | `packages/memory-store/ts/exploration/records.ts:393-395` |
| [`isSeenBy`](#interface-isSeenBy) | function | ×3 | ×3 | Whether one of `sessions`, agent sessions or chats, recorded `finding` or saw it again. | `packages/memory-store/ts/exploration/records.ts:409-411` |
| [`COMPLEXITY_SCALE`](#interface-COMPLEXITY_SCALE) | constant | ×2 | ×1 |  | `packages/memory-store/ts/exploration/records.ts:45` |
| [`EXPLORATION_CATEGORIES`](#interface-EXPLORATION_CATEGORIES) | constant | ×2 | ×1 | The categories an exploration's finders are asked for, in the order of the report. | `packages/memory-store/ts/exploration/records.ts:32` |
| [`Exploration`](#interface-Exploration) | type | ×2 | ×4 |  | `packages/memory-store/ts/exploration/records.ts:389` |
| [`FINDING_RECORD`](#interface-FINDING_RECORD) | constant | ×2 | ×7 |  | `packages/memory-store/ts/exploration/records.ts:383-387` |
| [`GAIN_SCALE`](#interface-GAIN_SCALE) | constant | ×2 | ×1 | What the levels of an explainer's assessment mean: explainers never see each other's work, and the overview sorts by… | `packages/memory-store/ts/exploration/records.ts:44` |
| [`STATUSES`](#interface-STATUSES) | constant | ×2 | ×1 |  | `packages/memory-store/ts/exploration/records.ts:33` |
| [`Sighting`](#interface-Sighting) | interface | ×2 | ×1 | One time the finding was reported; `date` is ISO 8601. | `packages/memory-store/ts/exploration/records.ts:48-53` |
| [`isResolved`](#interface-isResolved) | function | ×2 | ×4 |  | `packages/memory-store/ts/exploration/records.ts:301-303` |
| [`placesLine`](#interface-placesLine) | function | ×2 | ×2 | The places of a finding's evidence on one line. | `packages/memory-store/ts/exploration/records.ts:398-400` |
| [`repetitionKey`](#interface-repetitionKey) | function | ×2 | ×4 | Equal for two reports of one finding: same category, title and set of evidence places. | `packages/memory-store/ts/exploration/records.ts:403-406` |
| [`EXPLORATION_RECORD`](#interface-EXPLORATION_RECORD) | constant | ×1 | ×6 |  | `packages/memory-store/ts/exploration/records.ts:374-381` |
| [`ExplainFailure`](#interface-ExplainFailure) | interface | ×1 | ×0 | A run that left the finding without a usable outcome; `date` is ISO 8601. | `packages/memory-store/ts/exploration/records.ts:76-79` |
| [`MAX_SOLUTIONS`](#interface-MAX_SOLUTIONS) | constant | ×1 | ×1 |  | `packages/memory-store/ts/exploration/records.ts:41` |
| [`OPEN_RESOLUTION`](#interface-OPEN_RESOLUTION) | constant | ×1 | ×1 | The resolution fields of a finding that has none. | `packages/memory-store/ts/exploration/records.ts:82` |
| [`RESOLUTIONS`](#interface-RESOLUTIONS) | constant | ×1 | ×0 |  | `packages/memory-store/ts/exploration/records.ts:34` |
| [`Solution`](#interface-Solution) | interface | ×1 | ×0 |  | `packages/memory-store/ts/exploration/records.ts:55-60` |
| [`choiceAt`](#interface-choiceAt) | function | ×1 | ×4 |  | `packages/memory-store/ts/exploration/records.ts:187-189` |
| [`currentFinding`](#interface-currentFinding) | function | ×1 | ×2 | A finding as the log holds it in the shape every reader gets; a field it was stored without has its default. | `packages/memory-store/ts/exploration/records.ts:328-333` |
| [`explanationAt`](#interface-explanationAt) | function | ×1 | ×1 | The explanation in `value`, without unknown fields. | `packages/memory-store/ts/exploration/records.ts:197-211` |
| [`isResolvedAsGone`](#interface-isResolvedAsGone) | function | ×1 | ×1 | Whether `finding` is resolved because its problem is gone from the source, not dropped on purpose. | `packages/memory-store/ts/exploration/records.ts:306-309` |
| [`isTooCostly`](#interface-isTooCostly) | function | ×1 | ×1 | Whether solving a finding adds more complexity than it gains. | `packages/memory-store/ts/exploration/records.ts:286-288` |
| [`listAt`](#interface-listAt) | function | ×1 | ×1 |  | `packages/memory-store/ts/exploration/records.ts:191-194` |
| [`objectAt`](#interface-objectAt) | function | ×1 | ×2 |  | `packages/memory-store/ts/exploration/records.ts:179-181` |
| [`resolvingFinding`](#interface-resolvingFinding) | function | ×1 | ×1 | The finding whose resolution resolves `finding`: itself, or for a duplicate the one it repeats, through a chain of… | `packages/memory-store/ts/exploration/records.ts:294-299` |
| [`textAt`](#interface-textAt) | function | ×1 | ×3 |  | `packages/memory-store/ts/exploration/records.ts:183-185` |
| [`CLOSERS`](#interface-CLOSERS) | constant | ×0 | ×0 | Who closed a finding, by a resolution or as not real. | `packages/memory-store/ts/exploration/records.ts:40` |

<a id="interface-Finding"></a>

**`Finding`** · `packages/memory-store/ts/exploration/records.ts:390` · type · ×5 files · ×115 uses

```ts
export type Finding
```

<a id="interface-Explanation"></a>

**`Explanation`** · `packages/memory-store/ts/exploration/records.ts:63-73` · interface · ×4 files · ×5 uses

```ts
export interface Explanation
```

A finding in plain words, for a person who does not know the code.

<a id="interface-isJudgementDue"></a>

**`isJudgementDue`** · `packages/memory-store/ts/exploration/records.ts:414-419` · function · ×4 files · ×3 uses

```ts
export function isJudgementDue(finding: Finding, findings: readonly Finding[]): boolean
```

Whether `finding` needs a verdict: it is open, and proposed or a duplicate whose original among `findings` is rejected.

<a id="interface-LEVELS"></a>

**`LEVELS`** · `packages/memory-store/ts/exploration/records.ts:36` · constant · ×3 files · ×7 uses

```ts
export const LEVELS
```

How much a change gains and how much complexity it adds, from the most to the least.

<a id="interface-Level"></a>

**`Level`** · `packages/memory-store/ts/exploration/records.ts:38` · type · ×3 files · ×6 uses

```ts
export type Level
```

<a id="interface-evidencePlace"></a>

**`evidencePlace`** · `packages/memory-store/ts/exploration/records.ts:393-395` · function · ×3 files · ×4 uses

```ts
export function evidencePlace(entry: Evidence): string
```

Where one entry of evidence points: `file:line` or the command.

<a id="interface-isSeenBy"></a>

**`isSeenBy`** · `packages/memory-store/ts/exploration/records.ts:409-411` · function · ×3 files · ×3 uses

```ts
export function isSeenBy(finding: Finding, sessions: readonly string[]): boolean
```

Whether one of `sessions`, agent sessions or chats, recorded `finding` or saw it again.

<a id="interface-COMPLEXITY_SCALE"></a>

**`COMPLEXITY_SCALE`** · `packages/memory-store/ts/exploration/records.ts:45` · constant · ×2 files · ×1 uses

```ts
export const COMPLEXITY_SCALE
```

<a id="interface-EXPLORATION_CATEGORIES"></a>

**`EXPLORATION_CATEGORIES`** · `packages/memory-store/ts/exploration/records.ts:32` · constant · ×2 files · ×1 uses

```ts
export const EXPLORATION_CATEGORIES
```

The categories an exploration's finders are asked for, in the order of the report.

<a id="interface-Exploration"></a>

**`Exploration`** · `packages/memory-store/ts/exploration/records.ts:389` · type · ×2 files · ×4 uses

```ts
export type Exploration
```

<a id="interface-FINDING_RECORD"></a>

**`FINDING_RECORD`** · `packages/memory-store/ts/exploration/records.ts:383-387` · constant · ×2 files · ×7 uses

```ts
export const FINDING_RECORD
```

<a id="interface-GAIN_SCALE"></a>

**`GAIN_SCALE`** · `packages/memory-store/ts/exploration/records.ts:44` · constant · ×2 files · ×1 uses

```ts
export const GAIN_SCALE
```

What the levels of an explainer's assessment mean: explainers never see each other's work, and the overview sorts by them.

<a id="interface-STATUSES"></a>

**`STATUSES`** · `packages/memory-store/ts/exploration/records.ts:33` · constant · ×2 files · ×1 uses

```ts
export const STATUSES
```

<a id="interface-Sighting"></a>

**`Sighting`** · `packages/memory-store/ts/exploration/records.ts:48-53` · interface · ×2 files · ×1 uses

```ts
export interface Sighting
```

One time the finding was reported; `date` is ISO 8601.

<a id="interface-isResolved"></a>

**`isResolved`** · `packages/memory-store/ts/exploration/records.ts:301-303` · function · ×2 files · ×4 uses

```ts
export function isResolved(finding: Finding, findings: readonly Finding[]): boolean
```

<a id="interface-placesLine"></a>

**`placesLine`** · `packages/memory-store/ts/exploration/records.ts:398-400` · function · ×2 files · ×2 uses

```ts
export function placesLine({ evidence }: Pick<Finding, "evidence">): string
```

The places of a finding's evidence on one line.

<a id="interface-repetitionKey"></a>

**`repetitionKey`** · `packages/memory-store/ts/exploration/records.ts:403-406` · function · ×2 files · ×4 uses

```ts
export function repetitionKey({ title, category, evidence }: Pick<Finding, "title" | "category" | "evidence">): string
```

Equal for two reports of one finding: same category, title and set of evidence places.

<a id="interface-EXPLORATION_RECORD"></a>

**`EXPLORATION_RECORD`** · `packages/memory-store/ts/exploration/records.ts:374-381` · constant · ×1 files · ×6 uses

```ts
export const EXPLORATION_RECORD
```

<a id="interface-ExplainFailure"></a>

**`ExplainFailure`** · `packages/memory-store/ts/exploration/records.ts:76-79` · interface · ×1 files · ×0 uses

```ts
export interface ExplainFailure
```

A run that left the finding without a usable outcome; `date` is ISO 8601.

<a id="interface-MAX_SOLUTIONS"></a>

**`MAX_SOLUTIONS`** · `packages/memory-store/ts/exploration/records.ts:41` · constant · ×1 files · ×1 uses

```ts
export const MAX_SOLUTIONS
```

<a id="interface-OPEN_RESOLUTION"></a>

**`OPEN_RESOLUTION`** · `packages/memory-store/ts/exploration/records.ts:82` · constant · ×1 files · ×1 uses

```ts
export const OPEN_RESOLUTION
```

The resolution fields of a finding that has none.

<a id="interface-RESOLUTIONS"></a>

**`RESOLUTIONS`** · `packages/memory-store/ts/exploration/records.ts:34` · constant · ×1 files · ×0 uses

```ts
export const RESOLUTIONS
```

<a id="interface-Solution"></a>

**`Solution`** · `packages/memory-store/ts/exploration/records.ts:55-60` · interface · ×1 files · ×0 uses

```ts
export interface Solution
```

<a id="interface-choiceAt"></a>

**`choiceAt`** · `packages/memory-store/ts/exploration/records.ts:187-189` · function · ×1 files · ×4 uses

```ts
export function choiceAt<Choice extends string>(value: unknown, place: string, choices: readonly Choice[]): Choice
```

<a id="interface-currentFinding"></a>

**`currentFinding`** · `packages/memory-store/ts/exploration/records.ts:328-333` · function · ×1 files · ×2 uses

```ts
export function currentFinding(stored: Finding): Finding
```

A finding as the log holds it in the shape every reader gets; a field it was stored without has its default.

<a id="interface-explanationAt"></a>

**`explanationAt`** · `packages/memory-store/ts/exploration/records.ts:197-211` · function · ×1 files · ×1 uses

```ts
export function explanationAt(value: unknown, place: string): Explanation
```

The explanation in `value`, without unknown fields.

<a id="interface-isResolvedAsGone"></a>

**`isResolvedAsGone`** · `packages/memory-store/ts/exploration/records.ts:306-309` · function · ×1 files · ×1 uses

```ts
export function isResolvedAsGone(finding: Finding, findings: readonly Finding[]): boolean
```

Whether `finding` is resolved because its problem is gone from the source, not dropped on purpose.

<a id="interface-isTooCostly"></a>

**`isTooCostly`** · `packages/memory-store/ts/exploration/records.ts:286-288` · function · ×1 files · ×1 uses

```ts
export function isTooCostly(gain: Level, complexity: Level): boolean
```

Whether solving a finding adds more complexity than it gains.

<a id="interface-listAt"></a>

**`listAt`** · `packages/memory-store/ts/exploration/records.ts:191-194` · function · ×1 files · ×1 uses

```ts
export function listAt<Entry>(value: unknown, place: string, entryAt: (entry: unknown, place: string) => Entry): Entry[]
```

<a id="interface-objectAt"></a>

**`objectAt`** · `packages/memory-store/ts/exploration/records.ts:179-181` · function · ×1 files · ×2 uses

```ts
export function objectAt(value: unknown, place: string): Record<string, unknown>
```

<a id="interface-resolvingFinding"></a>

**`resolvingFinding`** · `packages/memory-store/ts/exploration/records.ts:294-299` · function · ×1 files · ×1 uses

```ts
export function resolvingFinding(finding: Finding, findings: readonly Finding[]): Finding | undefined
```

The finding whose resolution resolves `finding`: itself, or for a duplicate the one it repeats, through a chain of
duplicates; undefined while `finding` is open.

<a id="interface-textAt"></a>

**`textAt`** · `packages/memory-store/ts/exploration/records.ts:183-185` · function · ×1 files · ×3 uses

```ts
export function textAt(value: unknown, place: string): string
```

<a id="interface-CLOSERS"></a>

**`CLOSERS`** · `packages/memory-store/ts/exploration/records.ts:40` · constant · ×0 files · ×0 uses

```ts
export const CLOSERS
```

Who closed a finding, by a resolution or as not real.
