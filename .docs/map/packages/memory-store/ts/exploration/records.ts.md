# `packages/memory-store/ts/exploration/records.ts`

Defines what an exploration and a finding consist of, and the rules a finding, its verdict and resolution must keep.

An exploration is one search for problems in a repository, a finding one problem in it, proposed by a finder and settled by an explainer, an agent that also explains it to a person; a resolution says what became of it afterwards. The field descriptions double as the instructions agents read in the generated tool.

Consumes:
- The log primitive's contract: it runs `validate` on a write and refuses a missing required field itself, while a blank one passes it
- The agent contracts: the exploration categories, the levels, the most solutions, and the types of an explanation and a proposal
- The impacts and the check of one evidence entry from the module that defines the tool `report_finding`

Provides:
- The exploration categories, statuses and resolutions of findings, the categories in the order the report uses
- The fields a finder gives, apart from those a finding gets afterwards
- The one decision whether a finding is resolved: its own resolution, or for a duplicate that of the finding it repeats, through a chain
- Whether that resolution says the problem is gone (fixed or obsolete) and was not dropped on purpose
- Refusals with code `invalid` that name the field and the broken rule, an explanation's place included
- One shape for every reader: a finding stored in an older format is turned into the present one, with defaults for fields it lacks
- Whether an agent session or chat recorded a finding or saw it again
- What makes two reports the same finding: category, trimmed title and set of evidence places

Invariants:
- Rules for all write paths belong in `validate`, not in a role's schema: a direct write to the log passes no schema
- The fields a finder gives match the keys of a proposal, which the type check enforces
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
- `session` is filled in on every add from `MEMORY_STORE_SESSION`, else `PI_SESSION_ID`, unless the writing program sets it; a finder cannot
- A resolution needs a commit, except that of a dropped finding
- `clean_up_requested_on` is set only on the exploration `reported` and stands for all explorations of the repository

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
| [`Finding`](#interface-Finding) | type | ×5 | ×117 |  | `packages/memory-store/ts/exploration/records.ts:350` |
| [`Explanation`](#interface-Explanation) | type | ×4 | ×5 | A finding in plain words, for a person who does not know the code. | `packages/memory-store/ts/exploration/records.ts:31` |
| [`isJudgementDue`](#interface-isJudgementDue) | function | ×4 | ×3 | Whether `finding` needs a verdict: it is open, and proposed or a duplicate whose original among `findings` is rejected. | `packages/memory-store/ts/exploration/records.ts:374-379` |
| [`LEVELS`](#interface-LEVELS) | unknown | ×3 | ×5 |  | `packages/memory-store/ts/exploration/records.ts:9` |
| [`evidencePlace`](#interface-evidencePlace) | function | ×3 | ×4 | Where one entry of evidence points: `file:line` or the command. | `packages/memory-store/ts/exploration/records.ts:353-355` |
| [`isSeenBy`](#interface-isSeenBy) | function | ×3 | ×3 | Whether one of `sessions`, agent sessions or chats, recorded `finding` or saw it again. | `packages/memory-store/ts/exploration/records.ts:369-371` |
| [`COMPLEXITY_SCALE`](#interface-COMPLEXITY_SCALE) | constant | ×2 | ×1 |  | `packages/memory-store/ts/exploration/records.ts:20` |
| [`EXPLORATION_CATEGORIES`](#interface-EXPLORATION_CATEGORIES) | unknown | ×2 | ×1 |  | `packages/memory-store/ts/exploration/records.ts:9` |
| [`Exploration`](#interface-Exploration) | type | ×2 | ×4 |  | `packages/memory-store/ts/exploration/records.ts:349` |
| [`FINDING_RECORD`](#interface-FINDING_RECORD) | constant | ×2 | ×7 |  | `packages/memory-store/ts/exploration/records.ts:343-347` |
| [`GAIN_SCALE`](#interface-GAIN_SCALE) | constant | ×2 | ×1 |  | `packages/memory-store/ts/exploration/records.ts:19` |
| [`Level`](#interface-Level) | type | ×2 | ×4 | How much a change gains and how much complexity it adds, from the most to the least. | `packages/memory-store/ts/exploration/records.ts:15` |
| [`STATUSES`](#interface-STATUSES) | constant | ×2 | ×1 |  | `packages/memory-store/ts/exploration/records.ts:11` |
| [`Sighting`](#interface-Sighting) | interface | ×2 | ×1 | One time the finding was reported; `date` is ISO 8601. | `packages/memory-store/ts/exploration/records.ts:23-28` |
| [`isResolved`](#interface-isResolved) | function | ×2 | ×4 |  | `packages/memory-store/ts/exploration/records.ts:261-263` |
| [`placesLine`](#interface-placesLine) | function | ×2 | ×2 | The places of a finding's evidence on one line. | `packages/memory-store/ts/exploration/records.ts:358-360` |
| [`repetitionKey`](#interface-repetitionKey) | function | ×2 | ×4 | Equal for two reports of one finding: same category, title and set of evidence places. | `packages/memory-store/ts/exploration/records.ts:363-366` |
| [`EXPLORATION_RECORD`](#interface-EXPLORATION_RECORD) | constant | ×1 | ×6 |  | `packages/memory-store/ts/exploration/records.ts:334-341` |
| [`ExplainFailure`](#interface-ExplainFailure) | interface | ×1 | ×0 | A run that left the finding without a usable outcome; `date` is ISO 8601. | `packages/memory-store/ts/exploration/records.ts:38-41` |
| [`FindingProposal`](#interface-FindingProposal) | type | ×1 | ×3 | What a finder says about a finding, with its category as a free name and `boundary` always a list. | `packages/memory-store/ts/exploration/records.ts:35` |
| [`MAX_SOLUTIONS`](#interface-MAX_SOLUTIONS) | unknown | ×1 | ×1 |  | `packages/memory-store/ts/exploration/records.ts:9` |
| [`OPEN_RESOLUTION`](#interface-OPEN_RESOLUTION) | constant | ×1 | ×1 |  | `packages/memory-store/ts/exploration/records.ts:43` |
| [`PROPOSED_FIELDS`](#interface-PROPOSED_FIELDS) | constant | ×1 | ×2 | The generated tool does not list the options of a choice, so each choice's description names them. | `packages/memory-store/ts/exploration/records.ts:58-75` |
| [`RESOLUTIONS`](#interface-RESOLUTIONS) | constant | ×1 | ×0 |  | `packages/memory-store/ts/exploration/records.ts:12` |
| [`Solution`](#interface-Solution) | type | ×1 | ×0 |  | `packages/memory-store/ts/exploration/records.ts:32` |
| [`currentFinding`](#interface-currentFinding) | function | ×1 | ×2 | A stored finding, in the old format too, in the present shape; a field it was stored without has its default. | `packages/memory-store/ts/exploration/records.ts:288-293` |
| [`isResolvedAsGone`](#interface-isResolvedAsGone) | function | ×1 | ×1 | Whether `finding` is resolved because its problem is gone, not dropped on purpose. | `packages/memory-store/ts/exploration/records.ts:266-269` |
| [`isTooCostly`](#interface-isTooCostly) | function | ×1 | ×1 |  | `packages/memory-store/ts/exploration/records.ts:249-251` |
| [`objectAt`](#interface-objectAt) | function | ×1 | ×1 | `value` when it is an object, else throws `invalid` naming its `place`; so do the other `...At` functions. | `packages/memory-store/ts/exploration/records.ts:143-145` |
| [`resolvingFinding`](#interface-resolvingFinding) | function | ×1 | ×1 | The finding whose resolution counts for `finding`: itself or, for a duplicate, its original; undefined without one. | `packages/memory-store/ts/exploration/records.ts:254-259` |
| [`CLOSERS`](#interface-CLOSERS) | constant | ×0 | ×0 | Who closed a finding, by a resolution or as not real. | `packages/memory-store/ts/exploration/records.ts:17` |

<a id="interface-Finding"></a>

**`Finding`** · `packages/memory-store/ts/exploration/records.ts:350` · type · ×5 files · ×117 uses

```ts
export type Finding
```

<a id="interface-Explanation"></a>

**`Explanation`** · `packages/memory-store/ts/exploration/records.ts:31` · type · ×4 files · ×5 uses

```ts
export type Explanation
```

A finding in plain words, for a person who does not know the code.

<a id="interface-isJudgementDue"></a>

**`isJudgementDue`** · `packages/memory-store/ts/exploration/records.ts:374-379` · function · ×4 files · ×3 uses

```ts
export function isJudgementDue(finding: Finding, findings: readonly Finding[]): boolean
```

Whether `finding` needs a verdict: it is open, and proposed or a duplicate whose original among `findings` is rejected.

<a id="interface-LEVELS"></a>

**`LEVELS`** · `packages/memory-store/ts/exploration/records.ts:9` · unknown · ×3 files · ×5 uses

<a id="interface-evidencePlace"></a>

**`evidencePlace`** · `packages/memory-store/ts/exploration/records.ts:353-355` · function · ×3 files · ×4 uses

```ts
export function evidencePlace(entry: Evidence): string
```

Where one entry of evidence points: `file:line` or the command.

<a id="interface-isSeenBy"></a>

**`isSeenBy`** · `packages/memory-store/ts/exploration/records.ts:369-371` · function · ×3 files · ×3 uses

```ts
export function isSeenBy(finding: Finding, sessions: readonly string[]): boolean
```

Whether one of `sessions`, agent sessions or chats, recorded `finding` or saw it again.

<a id="interface-COMPLEXITY_SCALE"></a>

**`COMPLEXITY_SCALE`** · `packages/memory-store/ts/exploration/records.ts:20` · constant · ×2 files · ×1 uses

```ts
export const COMPLEXITY_SCALE
```

<a id="interface-EXPLORATION_CATEGORIES"></a>

**`EXPLORATION_CATEGORIES`** · `packages/memory-store/ts/exploration/records.ts:9` · unknown · ×2 files · ×1 uses

<a id="interface-Exploration"></a>

**`Exploration`** · `packages/memory-store/ts/exploration/records.ts:349` · type · ×2 files · ×4 uses

```ts
export type Exploration
```

<a id="interface-FINDING_RECORD"></a>

**`FINDING_RECORD`** · `packages/memory-store/ts/exploration/records.ts:343-347` · constant · ×2 files · ×7 uses

```ts
export const FINDING_RECORD
```

<a id="interface-GAIN_SCALE"></a>

**`GAIN_SCALE`** · `packages/memory-store/ts/exploration/records.ts:19` · constant · ×2 files · ×1 uses

```ts
export const GAIN_SCALE
```

<a id="interface-Level"></a>

**`Level`** · `packages/memory-store/ts/exploration/records.ts:15` · type · ×2 files · ×4 uses

```ts
export type Level
```

How much a change gains and how much complexity it adds, from the most to the least.

<a id="interface-STATUSES"></a>

**`STATUSES`** · `packages/memory-store/ts/exploration/records.ts:11` · constant · ×2 files · ×1 uses

```ts
export const STATUSES
```

<a id="interface-Sighting"></a>

**`Sighting`** · `packages/memory-store/ts/exploration/records.ts:23-28` · interface · ×2 files · ×1 uses

```ts
export interface Sighting
```

One time the finding was reported; `date` is ISO 8601.

<a id="interface-isResolved"></a>

**`isResolved`** · `packages/memory-store/ts/exploration/records.ts:261-263` · function · ×2 files · ×4 uses

```ts
export function isResolved(finding: Finding, findings: readonly Finding[]): boolean
```

<a id="interface-placesLine"></a>

**`placesLine`** · `packages/memory-store/ts/exploration/records.ts:358-360` · function · ×2 files · ×2 uses

```ts
export function placesLine({ evidence }: Pick<Finding, "evidence">): string
```

The places of a finding's evidence on one line.

<a id="interface-repetitionKey"></a>

**`repetitionKey`** · `packages/memory-store/ts/exploration/records.ts:363-366` · function · ×2 files · ×4 uses

```ts
export function repetitionKey({ title, category, evidence }: Pick<Finding, "title" | "category" | "evidence">): string
```

Equal for two reports of one finding: same category, title and set of evidence places.

<a id="interface-EXPLORATION_RECORD"></a>

**`EXPLORATION_RECORD`** · `packages/memory-store/ts/exploration/records.ts:334-341` · constant · ×1 files · ×6 uses

```ts
export const EXPLORATION_RECORD
```

<a id="interface-ExplainFailure"></a>

**`ExplainFailure`** · `packages/memory-store/ts/exploration/records.ts:38-41` · interface · ×1 files · ×0 uses

```ts
export interface ExplainFailure
```

A run that left the finding without a usable outcome; `date` is ISO 8601.

<a id="interface-FindingProposal"></a>

**`FindingProposal`** · `packages/memory-store/ts/exploration/records.ts:35` · type · ×1 files · ×3 uses

```ts
export type FindingProposal
```

What a finder says about a finding, with its category as a free name and `boundary` always a list.

<a id="interface-MAX_SOLUTIONS"></a>

**`MAX_SOLUTIONS`** · `packages/memory-store/ts/exploration/records.ts:9` · unknown · ×1 files · ×1 uses

<a id="interface-OPEN_RESOLUTION"></a>

**`OPEN_RESOLUTION`** · `packages/memory-store/ts/exploration/records.ts:43` · constant · ×1 files · ×1 uses

```ts
export const OPEN_RESOLUTION
```

<a id="interface-PROPOSED_FIELDS"></a>

**`PROPOSED_FIELDS`** · `packages/memory-store/ts/exploration/records.ts:58-75` · constant · ×1 files · ×2 uses

```ts
export const PROPOSED_FIELDS
```

The generated tool does not list the options of a choice, so each choice's description names them.

<a id="interface-RESOLUTIONS"></a>

**`RESOLUTIONS`** · `packages/memory-store/ts/exploration/records.ts:12` · constant · ×1 files · ×0 uses

```ts
export const RESOLUTIONS
```

<a id="interface-Solution"></a>

**`Solution`** · `packages/memory-store/ts/exploration/records.ts:32` · type · ×1 files · ×0 uses

```ts
export type Solution
```

<a id="interface-currentFinding"></a>

**`currentFinding`** · `packages/memory-store/ts/exploration/records.ts:288-293` · function · ×1 files · ×2 uses

```ts
export function currentFinding(stored: Finding): Finding
```

A stored finding, in the old format too, in the present shape; a field it was stored without has its default.

<a id="interface-isResolvedAsGone"></a>

**`isResolvedAsGone`** · `packages/memory-store/ts/exploration/records.ts:266-269` · function · ×1 files · ×1 uses

```ts
export function isResolvedAsGone(finding: Finding, findings: readonly Finding[]): boolean
```

Whether `finding` is resolved because its problem is gone, not dropped on purpose.

<a id="interface-isTooCostly"></a>

**`isTooCostly`** · `packages/memory-store/ts/exploration/records.ts:249-251` · function · ×1 files · ×1 uses

```ts
export function isTooCostly(gain: Level, complexity: Level): boolean
```

<a id="interface-objectAt"></a>

**`objectAt`** · `packages/memory-store/ts/exploration/records.ts:143-145` · function · ×1 files · ×1 uses

```ts
export function objectAt(value: unknown, place: string): Record<string, unknown>
```

`value` when it is an object, else throws `invalid` naming its `place`; so do the other `...At` functions.

<a id="interface-resolvingFinding"></a>

**`resolvingFinding`** · `packages/memory-store/ts/exploration/records.ts:254-259` · function · ×1 files · ×1 uses

```ts
export function resolvingFinding(finding: Finding, findings: readonly Finding[]): Finding | undefined
```

The finding whose resolution counts for `finding`: itself or, for a duplicate, its original; undefined without one.

<a id="interface-CLOSERS"></a>

**`CLOSERS`** · `packages/memory-store/ts/exploration/records.ts:17` · constant · ×0 files · ×0 uses

```ts
export const CLOSERS
```

Who closed a finding, by a resolution or as not real.
