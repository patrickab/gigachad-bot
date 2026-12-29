# `packages/memory-store/ts/exploration/index.ts`

Library through which many agents record, check and resolve problems found in one repository, and get a report of them.
Entry: Library `memory-store/exploration`

An exploration is one such search, with a goal and a yardstick for what counts. Single findings are added and listed by a finder's request; programs that hold whole agent reports load them in bulk, and a caller marks findings resolved or opens them again. What agents notice while working on something else is kept in one more exploration per repository, named `reported`. An explainer, an agent that checks findings and explains them to a person, gets its request here and its answer is applied here (`explainer.ts`); what the app's Findings panel reads and dismisses (`panel.ts`) is published from here too. The library stores and renders, and starts no agent itself.

Consumes:
- The memory-store core for logs, schemas and path checks, reached through the plugin kit
- The record rules, which are run before a proposal is stored and before an exploration is created
- The decisions what a report, an import or an explainer's answer does to the findings held, which it runs under the log's lock

Provides:
- A finder's request: adds or lists findings and answers text with an error flag, a refused request included; throws `not_found` for an unknown exploration
- The finder's list leaves out resolved findings unless `data.all` is true, shows the places of each and ends with unresolved and resolved counts per category
- Bulk adding in one append, all or nothing: repeated proposals are skipped, so the same report can be loaded twice
- A proposal that repeats a finding resolved as fixed or obsolete, itself or through its original, is added again as a new one; one repeating an open, rejected or dropped finding is skipped
- Applying an explainer's answer in one append, with the given findings it missed and the outcomes it refused
- Marking findings resolved as the user's (replacing an earlier resolution), leaving out those the caller's `isIncluded` refuses; an unknown id is refused
- Reopening a finding that is rejected or has a resolution of its own; a rejected one becomes proposed again
- One clean-up request per repository at a time, kept until it is finished
- A `not_found` error for an exploration that was not started; reading the reported findings then answers an empty list, and a clean-up counts as not requested
- `canHoldExplorations` tells whether a repository folder name can be a memory store; for one that cannot (such as `.os`) the reads answer empty, a clean-up counts as not requested and none runs
- Listing explorations narrowed by sessions, and reading one for the panel, pass over an exploration whose stored data is damaged or unreadable; any other error is thrown
- Reporting one finding: the first report, non-empty import or clean-up request of a repository creates its log, parallel ones included
- Reporting, importing and requesting a clean-up for a repository folder name that cannot be a memory store throw `invalid_path` with the naming rule
- Importing findings from another source, each once by the id of its source record
- The Findings panel's reading, details and dismissal, re-exported from `panel.ts`

Invariants:
- A proposal sets no verdict and no resolution field
- A resolved finding is never due for judgement
- In bulk adding, two proposals with the same title, category and set of evidence places count as one finding; a finder's request adds both
- A start is validated before its store is created, so a start with invalid fields leaves none behind
- A new finding field is not part of a proposal unless it is among the proposed fields of `records.ts`
- Every read of the finding log, also the one a write decides on, gives findings in the present shape, whatever format their lines have
- The look-up for a repeated report and its write happen in one append under the log's lock

State:
- Per exploration a memory_store folder with `exploration.jsonl` (one item) and `findings.jsonl`, which begins with the first finding
- The time of an unfinished clean-up request, on the item of the exploration `reported`

Facts:
- An `id` or `reason` inside a finder's `data` is discarded, because the log would read them as its own parameters
- The date of a resolution is set here, in UTC
- `applyExplainerReport` recognises a clean-up report applied twice by `by`, so each run needs its own name
- Starting an exploration that already exists is refused; the first report takes that refusal for a parallel first report and goes on
- An import is one append per role, because an append carries one author: a faulty entry refuses its role's entries, those of roles written before stay
- `index.ts` and `panel.ts` import each other

## Directory

- [`packages/memory-store/ts/exploration/`](../exploration.md)

## Imports

- [`packages/memory-store/ts/exploration/explainer.ts`](explainer.ts.md)
- [`packages/memory-store/ts/exploration/panel.ts`](panel.ts.md)
- [`packages/memory-store/ts/exploration/records.ts`](records.ts.md)
- [`packages/memory-store/ts/exploration/report-tool.ts`](report-tool.ts.md)
- [`packages/memory-store/ts/exploration/report.ts`](report.ts.md)
- [`packages/memory-store/ts/exploration/reported.ts`](reported.ts.md)
- [`packages/memory-store/ts/plugin-kit.ts`](../plugin-kit.ts.md)

## Imported by

- [`factory/preview_findings.ts`](../../../../factory/preview_findings.ts.md)
- [`packages/memory-store/ts/exploration/cli.ts`](cli.ts.md)
- [`packages/memory-store/ts/exploration/panel.ts`](panel.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`resolveFindings`](#interface-resolveFindings) | function | ×3 | ×3 | Marks the findings `ids` resolved, all or none; their verdicts stay and an earlier resolution is replaced. Those… | `packages/memory-store/ts/exploration/index.ts:384-406` |
| [`applyExplainerReport`](#interface-applyExplainerReport) | function | ×2 | ×2 | Applies every usable outcome of `report`, an `ExplainerReport`; throws `invalid` for one of another shape. `by` names… | `packages/memory-store/ts/exploration/index.ts:357-371` |
| [`readFindings`](#interface-readFindings) | function | ×2 | ×3 | Every finding of a started exploration, in the order added. | `packages/memory-store/ts/exploration/index.ts:195-198` |
| [`startExploration`](#interface-startExploration) | function | ×2 | ×2 | Starts the exploration at the path `exploration` with `start`, an object of the texts `goal`, `yardstick` and… | `packages/memory-store/ts/exploration/index.ts:157-168` |
| [`Evidence`](report-tool.ts.md#interface-Evidence) | re-export | ×1 | ×3 | from packages/memory-store/ts/exploration/report-tool.ts | `packages/memory-store/ts/exploration/index.ts:32` |
| [`ExplainerRun`](explainer.ts.md#interface-ExplainerRun) | re-export | ×1 | ×2 | from packages/memory-store/ts/exploration/explainer.ts | `packages/memory-store/ts/exploration/index.ts:30` |
| [`Explanation`](records.ts.md#interface-Explanation) | re-export | ×1 | ×2 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:26` |
| [`FinderRequest`](#interface-FinderRequest) | type | ×1 | ×1 | `list` shows the finding `id` in full, or without one an index of those matching `data`. | `packages/memory-store/ts/exploration/index.ts:171` |
| [`FindingOutcome`](explainer.ts.md#interface-FindingOutcome) | re-export | ×1 | ×2 | from packages/memory-store/ts/exploration/explainer.ts | `packages/memory-store/ts/exploration/index.ts:30` |
| [`FindingReport`](report-tool.ts.md#interface-FindingReport) | re-export | ×1 | ×5 | from packages/memory-store/ts/exploration/report-tool.ts | `packages/memory-store/ts/exploration/index.ts:32` |
| [`REPORTED_EXPLORATION`](reported.ts.md#interface-REPORTED_EXPLORATION) | re-export | ×1 | ×2 | from packages/memory-store/ts/exploration/reported.ts | `packages/memory-store/ts/exploration/index.ts:35` |
| [`ReportSource`](reported.ts.md#interface-ReportSource) | re-export | ×1 | ×2 | from packages/memory-store/ts/exploration/reported.ts | `packages/memory-store/ts/exploration/index.ts:35` |
| [`Resolution`](#interface-Resolution) | interface | ×1 | ×1 | What a caller says to resolve findings; the date of the marking is set here. | `packages/memory-store/ts/exploration/index.ts:43-48` |
| [`addFindings`](#interface-addFindings) | function | ×1 | ×1 | Adds `proposals`, all or none, and answers those added. One whose title, category and places of evidence a held finding… | `packages/memory-store/ts/exploration/index.ts:220-240` |
| [`answerFinder`](#interface-answerFinder) | function | ×1 | ×1 | The text a finder gets for its request; a refused one is answered too. Throws `not_found` for an unknown exploration. | `packages/memory-store/ts/exploration/index.ts:174-180` |
| [`explainerBrief`](#interface-explainerBrief) | function | ×1 | ×1 | The explainer's whole request: instructions, the given findings in full, one line per other open finding. | `packages/memory-store/ts/exploration/index.ts:349-351` |
| [`isCleanUpRunning`](#interface-isCleanUpRunning) | function | ×1 | ×1 | Whether a clean-up is requested and not finished. | `packages/memory-store/ts/exploration/index.ts:344-346` |
| [`isJudgementDue`](records.ts.md#interface-isJudgementDue) | re-export | ×1 | ×1 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:25` |
| [`leftToCleanUp`](explainer.ts.md#interface-leftToCleanUp) | re-export | ×1 | ×1 | from packages/memory-store/ts/exploration/explainer.ts | `packages/memory-store/ts/exploration/index.ts:29` |
| [`listExplorations`](#interface-listExplorations) | function | ×1 | ×1 | The paths of the explorations of `repository`, the last changed first; none for a name that cannot be a memory store.… | `packages/memory-store/ts/exploration/index.ts:134-151` |
| [`readFindingsUnlessDamaged`](#interface-readFindingsUnlessDamaged) | function | ×1 | ×1 | The findings of `exploration`, null when its stored data is damaged or unreadable; any other error is thrown. | `packages/memory-store/ts/exploration/index.ts:207-214` |
| [`recordExplainFailure`](#interface-recordExplainFailure) | function | ×1 | ×1 | Adds one failure to those of `run.ids` that are still open and unexplained; nothing for a clean-up. | `packages/memory-store/ts/exploration/index.ts:374-378` |
| [`renderOverview`](#interface-renderOverview) | function | ×1 | ×1 | The short form as Markdown: open findings by priority, then those not checked, closed and settled. | `packages/memory-store/ts/exploration/index.ts:438-441` |
| [`renderReport`](#interface-renderReport) | function | ×1 | ×1 | The report as Markdown: the unresolved findings, with `all` the resolved ones too. | `packages/memory-store/ts/exploration/index.ts:432-435` |
| [`reopenFindings`](#interface-reopenFindings) | function | ×1 | ×1 | Opens the findings `ids` again, all or none, so that no explainer closes them again; a rejected one becomes proposed.… | `packages/memory-store/ts/exploration/index.ts:412-419` |
| [`reportFinding`](#interface-reportFinding) | function | ×1 | ×2 | Stores what an agent noticed in `repository`, or counts it as one more sighting of the finding it repeats. | `packages/memory-store/ts/exploration/index.ts:274-290` |
| [`reportedPath`](#interface-reportedPath) | constant | ×1 | ×1 |  | `packages/memory-store/ts/exploration/index.ts:242` |
| [`AgentAnswer`](../agent-answers.ts.md#interface-AgentAnswer) | re-export | ×0 | ×0 | from packages/memory-store/ts/agent-answers.ts | `packages/memory-store/ts/exploration/index.ts:33` |
| [`COMPLEXITY_SCALE`](records.ts.md#interface-COMPLEXITY_SCALE) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:25` |
| [`CategoryNumbers`](reported.ts.md#interface-CategoryNumbers) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/reported.ts | `packages/memory-store/ts/exploration/index.ts:35` |
| [`EXPLORATION_CATEGORIES`](#interface-EXPLORATION_CATEGORIES) | re-export | ×0 | ×0 |  | `packages/memory-store/ts/exploration/index.ts:24-27` |
| [`ExplainFailure`](records.ts.md#interface-ExplainFailure) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:26` |
| [`ExplainerReport`](explainer.ts.md#interface-ExplainerReport) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/explainer.ts | `packages/memory-store/ts/exploration/index.ts:30` |
| [`ExplainerRunKind`](explainer.ts.md#interface-ExplainerRunKind) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/explainer.ts | `packages/memory-store/ts/exploration/index.ts:30` |
| [`ExplanationState`](explainer.ts.md#interface-ExplanationState) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/explainer.ts | `packages/memory-store/ts/exploration/index.ts:30` |
| [`Exploration`](records.ts.md#interface-Exploration) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:26` |
| [`Finding`](records.ts.md#interface-Finding) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:26` |
| [`FindingDetails`](panel.ts.md#interface-FindingDetails) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/panel.ts | `packages/memory-store/ts/exploration/index.ts:38` |
| [`FindingHead`](panel.ts.md#interface-FindingHead) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/panel.ts | `packages/memory-store/ts/exploration/index.ts:38` |
| [`FindingProposal`](records.ts.md#interface-FindingProposal) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:26` |
| [`FindingRef`](panel.ts.md#interface-FindingRef) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/panel.ts | `packages/memory-store/ts/exploration/index.ts:38` |
| [`FindingSection`](panel.ts.md#interface-FindingSection) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/panel.ts | `packages/memory-store/ts/exploration/index.ts:39` |
| [`FindingsPanel`](panel.ts.md#interface-FindingsPanel) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/panel.ts | `packages/memory-store/ts/exploration/index.ts:39` |
| [`GAIN_SCALE`](records.ts.md#interface-GAIN_SCALE) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:25` |
| [`IMPACTS`](#interface-IMPACTS) | re-export | ×0 | ×0 |  | `packages/memory-store/ts/exploration/index.ts:32` |
| [`ImportedFinding`](reported.ts.md#interface-ImportedFinding) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/reported.ts | `packages/memory-store/ts/exploration/index.ts:35` |
| [`LEVELS`](#interface-LEVELS) | re-export | ×0 | ×0 |  | `packages/memory-store/ts/exploration/index.ts:24-27` |
| [`Level`](records.ts.md#interface-Level) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:26` |
| [`MAX_CLEANED_TOGETHER`](explainer.ts.md#interface-MAX_CLEANED_TOGETHER) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/explainer.ts | `packages/memory-store/ts/exploration/index.ts:29` |
| [`MAX_EXPLAINED_TOGETHER`](explainer.ts.md#interface-MAX_EXPLAINED_TOGETHER) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/explainer.ts | `packages/memory-store/ts/exploration/index.ts:29` |
| [`PanelRequest`](panel.ts.md#interface-PanelRequest) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/panel.ts | `packages/memory-store/ts/exploration/index.ts:39` |
| [`PanelSection`](panel.ts.md#interface-PanelSection) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/panel.ts | `packages/memory-store/ts/exploration/index.ts:39` |
| [`RESOLUTIONS`](records.ts.md#interface-RESOLUTIONS) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:25` |
| [`ReportOutcome`](reported.ts.md#interface-ReportOutcome) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/reported.ts | `packages/memory-store/ts/exploration/index.ts:35` |
| [`STATUSES`](records.ts.md#interface-STATUSES) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:25` |
| [`Sighting`](records.ts.md#interface-Sighting) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:26` |
| [`Solution`](records.ts.md#interface-Solution) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:26` |
| [`canHoldExplorations`](#interface-canHoldExplorations) | function | ×0 | ×0 | Whether anything can be kept for `repository`: a folder name such as `.os` cannot be a memory store. | `packages/memory-store/ts/exploration/index.ts:125-128` |
| [`categoryNumbers`](reported.ts.md#interface-categoryNumbers) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/reported.ts | `packages/memory-store/ts/exploration/index.ts:35` |
| [`dismissFindings`](panel.ts.md#interface-dismissFindings) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/panel.ts | `packages/memory-store/ts/exploration/index.ts:38` |
| [`explanationState`](explainer.ts.md#interface-explanationState) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/explainer.ts | `packages/memory-store/ts/exploration/index.ts:29` |
| [`findingProposal`](#interface-findingProposal) | function | ×0 | ×0 | `data` checked, with defaults for a missing `area` or `boundary`; throws `invalid` naming the wrong field. | `packages/memory-store/ts/exploration/index.ts:183-192` |
| [`finishCleanUp`](#interface-finishCleanUp) | function | ×0 | ×0 | Takes the request of a clean-up away; changes nothing without one. | `packages/memory-store/ts/exploration/index.ts:335-341` |
| [`importFindings`](#interface-importFindings) | function | ×0 | ×0 | Adds the findings whose `imported_from` is not held yet; they never count as repeats of each other. | `packages/memory-store/ts/exploration/index.ts:293-306` |
| [`isClosedByExplainer`](explainer.ts.md#interface-isClosedByExplainer) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/explainer.ts | `packages/memory-store/ts/exploration/index.ts:29` |
| [`isResolved`](records.ts.md#interface-isResolved) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:25` |
| [`outdatedFindings`](reported.ts.md#interface-outdatedFindings) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/reported.ts | `packages/memory-store/ts/exploration/index.ts:35` |
| [`placesLine`](records.ts.md#interface-placesLine) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:25` |
| [`readExplainerAnswer`](explainer.ts.md#interface-readExplainerAnswer) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/explainer.ts | `packages/memory-store/ts/exploration/index.ts:29` |
| [`readFindingDetails`](panel.ts.md#interface-readFindingDetails) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/panel.ts | `packages/memory-store/ts/exploration/index.ts:38` |
| [`readFindingsPanel`](panel.ts.md#interface-readFindingsPanel) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/panel.ts | `packages/memory-store/ts/exploration/index.ts:38` |
| [`readReportedFindings`](#interface-readReportedFindings) | function | ×0 | ×0 | The reported findings in the order added; `[]` when none was ever reported. | `packages/memory-store/ts/exploration/index.ts:309-312` |
| [`reportAnswer`](reported.ts.md#interface-reportAnswer) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/reported.ts | `packages/memory-store/ts/exploration/index.ts:35` |
| [`requestCleanUp`](#interface-requestCleanUp) | function | ×0 | ×0 | Records a clean-up of all explorations of `repository` and answers its time; throws `refused` when one is not finished. | `packages/memory-store/ts/exploration/index.ts:315-324` |
| [`requestedCleanUp`](#interface-requestedCleanUp) | function | ×0 | ×0 | The time of the unfinished clean-up of `repository`, null without one. | `packages/memory-store/ts/exploration/index.ts:327-332` |
| [`waitingForExplanation`](explainer.ts.md#interface-waitingForExplanation) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/explainer.ts | `packages/memory-store/ts/exploration/index.ts:29` |

<a id="interface-resolveFindings"></a>

**`resolveFindings`** · `packages/memory-store/ts/exploration/index.ts:384-406` · function · ×3 files · ×3 uses

```ts
export async function resolveFindings(
  exploration: string,
  ids: readonly string[],
  resolution: Resolution,
  by: string,
  { isIncluded = () => true, ...options }: StoreOptions & { isIncluded?: (finding: Finding) => boolean } = {},
): Promise<void>
```

Marks the findings `ids` resolved, all or none; their verdicts stay and an earlier resolution is replaced.
Those `isIncluded` refuses are left as they are.

<a id="interface-applyExplainerReport"></a>

**`applyExplainerReport`** · `packages/memory-store/ts/exploration/index.ts:357-371` · function · ×2 files · ×2 uses

```ts
export async function applyExplainerReport(
  run: ExplainerRun,
  report: unknown,
  by: string,
  options: StoreOptions = {},
): Promise<{ missed: UnusedOutcome[]; refused: UnusedOutcome[] }>
```

Applies every usable outcome of `report`, an `ExplainerReport`; throws `invalid` for one of another shape.
`by` names the run: a report applied again under the same name changes nothing, so each run needs a name of its own.

<a id="interface-readFindings"></a>

**`readFindings`** · `packages/memory-store/ts/exploration/index.ts:195-198` · function · ×2 files · ×3 uses

```ts
export async function readFindings(exploration: string, options: StoreOptions = {}): Promise<Finding[]>
```

Every finding of a started exploration, in the order added.

<a id="interface-startExploration"></a>

**`startExploration`** · `packages/memory-store/ts/exploration/index.ts:157-168` · function · ×2 files · ×2 uses

```ts
export async function startExploration(exploration: string, start: unknown, options: StoreOptions = {}): Promise<void>
```

Starts the exploration at the path `exploration` with `start`, an object of the texts `goal`, `yardstick` and `repository`.
Throws `invalid` for a wrong `start` and `refused` when the exploration exists already.

<a id="interface-Evidence"></a>

**`Evidence`** · `packages/memory-store/ts/exploration/index.ts:32` · re-export · ×1 files · ×3 uses

Defined in [`packages/memory-store/ts/exploration/report-tool.ts`](report-tool.ts.md#interface-Evidence)

<a id="interface-ExplainerRun"></a>

**`ExplainerRun`** · `packages/memory-store/ts/exploration/index.ts:30` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/exploration/explainer.ts`](explainer.ts.md#interface-ExplainerRun)

<a id="interface-Explanation"></a>

**`Explanation`** · `packages/memory-store/ts/exploration/index.ts:26` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-Explanation)

<a id="interface-FinderRequest"></a>

**`FinderRequest`** · `packages/memory-store/ts/exploration/index.ts:171` · type · ×1 files · ×1 uses

```ts
export type FinderRequest
```

`list` shows the finding `id` in full, or without one an index of those matching `data`.

<a id="interface-FindingOutcome"></a>

**`FindingOutcome`** · `packages/memory-store/ts/exploration/index.ts:30` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/exploration/explainer.ts`](explainer.ts.md#interface-FindingOutcome)

<a id="interface-FindingReport"></a>

**`FindingReport`** · `packages/memory-store/ts/exploration/index.ts:32` · re-export · ×1 files · ×5 uses

Defined in [`packages/memory-store/ts/exploration/report-tool.ts`](report-tool.ts.md#interface-FindingReport)

<a id="interface-REPORTED_EXPLORATION"></a>

**`REPORTED_EXPLORATION`** · `packages/memory-store/ts/exploration/index.ts:35` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/exploration/reported.ts`](reported.ts.md#interface-REPORTED_EXPLORATION)

<a id="interface-ReportSource"></a>

**`ReportSource`** · `packages/memory-store/ts/exploration/index.ts:35` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/exploration/reported.ts`](reported.ts.md#interface-ReportSource)

<a id="interface-Resolution"></a>

**`Resolution`** · `packages/memory-store/ts/exploration/index.ts:43-48` · interface · ×1 files · ×1 uses

```ts
export interface Resolution
```

What a caller says to resolve findings; the date of the marking is set here.

<a id="interface-addFindings"></a>

**`addFindings`** · `packages/memory-store/ts/exploration/index.ts:220-240` · function · ×1 files · ×1 uses

```ts
export async function addFindings(
  exploration: string,
  proposals: readonly FindingProposal[],
  by: string,
  options: StoreOptions = {},
): Promise<Finding[]>
```

Adds `proposals`, all or none, and answers those added. One whose title, category and places of evidence a held finding
has already is skipped, unless that one is resolved as fixed or obsolete.

<a id="interface-answerFinder"></a>

**`answerFinder`** · `packages/memory-store/ts/exploration/index.ts:174-180` · function · ×1 files · ×1 uses

```ts
export async function answerFinder(exploration: string, request: FinderRequest, options: StoreOptions = {}): Promise<{ text: string; isError: boolean }>
```

The text a finder gets for its request; a refused one is answered too. Throws `not_found` for an unknown exploration.

<a id="interface-explainerBrief"></a>

**`explainerBrief`** · `packages/memory-store/ts/exploration/index.ts:349-351` · function · ×1 files · ×1 uses

```ts
export async function explainerBrief(run: ExplainerRun, options: StoreOptions = {}): Promise<string>
```

The explainer's whole request: instructions, the given findings in full, one line per other open finding.

<a id="interface-isCleanUpRunning"></a>

**`isCleanUpRunning`** · `packages/memory-store/ts/exploration/index.ts:344-346` · function · ×1 files · ×1 uses

```ts
export async function isCleanUpRunning(repository: string, options: StoreOptions = {}): Promise<boolean>
```

Whether a clean-up is requested and not finished.

<a id="interface-isJudgementDue"></a>

**`isJudgementDue`** · `packages/memory-store/ts/exploration/index.ts:25` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-isJudgementDue)

<a id="interface-leftToCleanUp"></a>

**`leftToCleanUp`** · `packages/memory-store/ts/exploration/index.ts:29` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/exploration/explainer.ts`](explainer.ts.md#interface-leftToCleanUp)

<a id="interface-listExplorations"></a>

**`listExplorations`** · `packages/memory-store/ts/exploration/index.ts:134-151` · function · ×1 files · ×1 uses

```ts
export async function listExplorations(repository: string, { sessions, ...options }: StoreOptions & SessionScope = {}): Promise<string[]>
```

The paths of the explorations of `repository`, the last changed first; none for a name that cannot be a memory store.
With `sessions` only those holding a finding of one; a damaged exploration is then left out.

<a id="interface-readFindingsUnlessDamaged"></a>

**`readFindingsUnlessDamaged`** · `packages/memory-store/ts/exploration/index.ts:207-214` · function · ×1 files · ×1 uses

```ts
export async function readFindingsUnlessDamaged(exploration: string, options: StoreOptions): Promise<Finding[] | null>
```

The findings of `exploration`, null when its stored data is damaged or unreadable; any other error is thrown.

<a id="interface-recordExplainFailure"></a>

**`recordExplainFailure`** · `packages/memory-store/ts/exploration/index.ts:374-378` · function · ×1 files · ×1 uses

```ts
export async function recordExplainFailure(run: ExplainerRun, reason: string, by: string, options: StoreOptions = {}): Promise<void>
```

Adds one failure to those of `run.ids` that are still open and unexplained; nothing for a clean-up.

<a id="interface-renderOverview"></a>

**`renderOverview`** · `packages/memory-store/ts/exploration/index.ts:438-441` · function · ×1 files · ×1 uses

```ts
export async function renderOverview(exploration: string, { sessions, ...options }: StoreOptions & SessionScope = {}): Promise<string>
```

The short form as Markdown: open findings by priority, then those not checked, closed and settled.

<a id="interface-renderReport"></a>

**`renderReport`** · `packages/memory-store/ts/exploration/index.ts:432-435` · function · ×1 files · ×1 uses

```ts
export async function renderReport(exploration: string, options: StoreOptions & { all?: boolean } = {}): Promise<string>
```

The report as Markdown: the unresolved findings, with `all` the resolved ones too.

<a id="interface-reopenFindings"></a>

**`reopenFindings`** · `packages/memory-store/ts/exploration/index.ts:412-419` · function · ×1 files · ×1 uses

```ts
export async function reopenFindings(exploration: string, ids: readonly string[], by: string, options: StoreOptions = {}): Promise<void>
```

Opens the findings `ids` again, all or none, so that no explainer closes them again; a rejected one becomes proposed.
Throws `refused` for one that is neither resolved nor rejected.

<a id="interface-reportFinding"></a>

**`reportFinding`** · `packages/memory-store/ts/exploration/index.ts:274-290` · function · ×1 files · ×2 uses

```ts
export async function reportFinding(
  repository: string,
  report: FindingReport,
  source: ReportSource,
  options: StoreOptions = {},
): Promise<ReportOutcome>
```

Stores what an agent noticed in `repository`, or counts it as one more sighting of the finding it repeats.

<a id="interface-reportedPath"></a>

**`reportedPath`** · `packages/memory-store/ts/exploration/index.ts:242` · constant · ×1 files · ×1 uses

```ts
export const reportedPath
```

<a id="interface-AgentAnswer"></a>

**`AgentAnswer`** · `packages/memory-store/ts/exploration/index.ts:33` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/agent-answers.ts`](../agent-answers.ts.md#interface-AgentAnswer)

<a id="interface-COMPLEXITY_SCALE"></a>

**`COMPLEXITY_SCALE`** · `packages/memory-store/ts/exploration/index.ts:25` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-COMPLEXITY_SCALE)

<a id="interface-CategoryNumbers"></a>

**`CategoryNumbers`** · `packages/memory-store/ts/exploration/index.ts:35` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/reported.ts`](reported.ts.md#interface-CategoryNumbers)

<a id="interface-EXPLORATION_CATEGORIES"></a>

**`EXPLORATION_CATEGORIES`** · `packages/memory-store/ts/exploration/index.ts:24-27` · re-export · ×0 files · ×0 uses

<a id="interface-ExplainFailure"></a>

**`ExplainFailure`** · `packages/memory-store/ts/exploration/index.ts:26` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-ExplainFailure)

<a id="interface-ExplainerReport"></a>

**`ExplainerReport`** · `packages/memory-store/ts/exploration/index.ts:30` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/explainer.ts`](explainer.ts.md#interface-ExplainerReport)

<a id="interface-ExplainerRunKind"></a>

**`ExplainerRunKind`** · `packages/memory-store/ts/exploration/index.ts:30` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/explainer.ts`](explainer.ts.md#interface-ExplainerRunKind)

<a id="interface-ExplanationState"></a>

**`ExplanationState`** · `packages/memory-store/ts/exploration/index.ts:30` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/explainer.ts`](explainer.ts.md#interface-ExplanationState)

<a id="interface-Exploration"></a>

**`Exploration`** · `packages/memory-store/ts/exploration/index.ts:26` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-Exploration)

<a id="interface-Finding"></a>

**`Finding`** · `packages/memory-store/ts/exploration/index.ts:26` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-Finding)

<a id="interface-FindingDetails"></a>

**`FindingDetails`** · `packages/memory-store/ts/exploration/index.ts:38` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/panel.ts`](panel.ts.md#interface-FindingDetails)

<a id="interface-FindingHead"></a>

**`FindingHead`** · `packages/memory-store/ts/exploration/index.ts:38` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/panel.ts`](panel.ts.md#interface-FindingHead)

<a id="interface-FindingProposal"></a>

**`FindingProposal`** · `packages/memory-store/ts/exploration/index.ts:26` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-FindingProposal)

<a id="interface-FindingRef"></a>

**`FindingRef`** · `packages/memory-store/ts/exploration/index.ts:38` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/panel.ts`](panel.ts.md#interface-FindingRef)

<a id="interface-FindingSection"></a>

**`FindingSection`** · `packages/memory-store/ts/exploration/index.ts:39` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/panel.ts`](panel.ts.md#interface-FindingSection)

<a id="interface-FindingsPanel"></a>

**`FindingsPanel`** · `packages/memory-store/ts/exploration/index.ts:39` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/panel.ts`](panel.ts.md#interface-FindingsPanel)

<a id="interface-GAIN_SCALE"></a>

**`GAIN_SCALE`** · `packages/memory-store/ts/exploration/index.ts:25` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-GAIN_SCALE)

<a id="interface-IMPACTS"></a>

**`IMPACTS`** · `packages/memory-store/ts/exploration/index.ts:32` · re-export · ×0 files · ×0 uses

<a id="interface-ImportedFinding"></a>

**`ImportedFinding`** · `packages/memory-store/ts/exploration/index.ts:35` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/reported.ts`](reported.ts.md#interface-ImportedFinding)

<a id="interface-LEVELS"></a>

**`LEVELS`** · `packages/memory-store/ts/exploration/index.ts:24-27` · re-export · ×0 files · ×0 uses

<a id="interface-Level"></a>

**`Level`** · `packages/memory-store/ts/exploration/index.ts:26` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-Level)

<a id="interface-MAX_CLEANED_TOGETHER"></a>

**`MAX_CLEANED_TOGETHER`** · `packages/memory-store/ts/exploration/index.ts:29` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/explainer.ts`](explainer.ts.md#interface-MAX_CLEANED_TOGETHER)

<a id="interface-MAX_EXPLAINED_TOGETHER"></a>

**`MAX_EXPLAINED_TOGETHER`** · `packages/memory-store/ts/exploration/index.ts:29` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/explainer.ts`](explainer.ts.md#interface-MAX_EXPLAINED_TOGETHER)

<a id="interface-PanelRequest"></a>

**`PanelRequest`** · `packages/memory-store/ts/exploration/index.ts:39` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/panel.ts`](panel.ts.md#interface-PanelRequest)

<a id="interface-PanelSection"></a>

**`PanelSection`** · `packages/memory-store/ts/exploration/index.ts:39` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/panel.ts`](panel.ts.md#interface-PanelSection)

<a id="interface-RESOLUTIONS"></a>

**`RESOLUTIONS`** · `packages/memory-store/ts/exploration/index.ts:25` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-RESOLUTIONS)

<a id="interface-ReportOutcome"></a>

**`ReportOutcome`** · `packages/memory-store/ts/exploration/index.ts:35` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/reported.ts`](reported.ts.md#interface-ReportOutcome)

<a id="interface-STATUSES"></a>

**`STATUSES`** · `packages/memory-store/ts/exploration/index.ts:25` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-STATUSES)

<a id="interface-Sighting"></a>

**`Sighting`** · `packages/memory-store/ts/exploration/index.ts:26` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-Sighting)

<a id="interface-Solution"></a>

**`Solution`** · `packages/memory-store/ts/exploration/index.ts:26` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-Solution)

<a id="interface-canHoldExplorations"></a>

**`canHoldExplorations`** · `packages/memory-store/ts/exploration/index.ts:125-128` · function · ×0 files · ×0 uses

```ts
export async function canHoldExplorations(repository: string, options: StoreOptions = {}): Promise<boolean>
```

Whether anything can be kept for `repository`: a folder name such as `.os` cannot be a memory store.

<a id="interface-categoryNumbers"></a>

**`categoryNumbers`** · `packages/memory-store/ts/exploration/index.ts:35` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/reported.ts`](reported.ts.md#interface-categoryNumbers)

<a id="interface-dismissFindings"></a>

**`dismissFindings`** · `packages/memory-store/ts/exploration/index.ts:38` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/panel.ts`](panel.ts.md#interface-dismissFindings)

<a id="interface-explanationState"></a>

**`explanationState`** · `packages/memory-store/ts/exploration/index.ts:29` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/explainer.ts`](explainer.ts.md#interface-explanationState)

<a id="interface-findingProposal"></a>

**`findingProposal`** · `packages/memory-store/ts/exploration/index.ts:183-192` · function · ×0 files · ×0 uses

```ts
export function findingProposal(data: unknown): FindingProposal
```

`data` checked, with defaults for a missing `area` or `boundary`; throws `invalid` naming the wrong field.

<a id="interface-finishCleanUp"></a>

**`finishCleanUp`** · `packages/memory-store/ts/exploration/index.ts:335-341` · function · ×0 files · ×0 uses

```ts
export async function finishCleanUp(repository: string, options: StoreOptions = {}): Promise<void>
```

Takes the request of a clean-up away; changes nothing without one.

<a id="interface-importFindings"></a>

**`importFindings`** · `packages/memory-store/ts/exploration/index.ts:293-306` · function · ×0 files · ×0 uses

```ts
export async function importFindings(
  repository: string,
  findings: ImportedFinding[],
  options: StoreOptions = {},
): Promise<{ imported: number; skipped: number }>
```

Adds the findings whose `imported_from` is not held yet; they never count as repeats of each other.

<a id="interface-isClosedByExplainer"></a>

**`isClosedByExplainer`** · `packages/memory-store/ts/exploration/index.ts:29` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/explainer.ts`](explainer.ts.md#interface-isClosedByExplainer)

<a id="interface-isResolved"></a>

**`isResolved`** · `packages/memory-store/ts/exploration/index.ts:25` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-isResolved)

<a id="interface-outdatedFindings"></a>

**`outdatedFindings`** · `packages/memory-store/ts/exploration/index.ts:35` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/reported.ts`](reported.ts.md#interface-outdatedFindings)

<a id="interface-placesLine"></a>

**`placesLine`** · `packages/memory-store/ts/exploration/index.ts:25` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-placesLine)

<a id="interface-readExplainerAnswer"></a>

**`readExplainerAnswer`** · `packages/memory-store/ts/exploration/index.ts:29` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/explainer.ts`](explainer.ts.md#interface-readExplainerAnswer)

<a id="interface-readFindingDetails"></a>

**`readFindingDetails`** · `packages/memory-store/ts/exploration/index.ts:38` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/panel.ts`](panel.ts.md#interface-readFindingDetails)

<a id="interface-readFindingsPanel"></a>

**`readFindingsPanel`** · `packages/memory-store/ts/exploration/index.ts:38` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/panel.ts`](panel.ts.md#interface-readFindingsPanel)

<a id="interface-readReportedFindings"></a>

**`readReportedFindings`** · `packages/memory-store/ts/exploration/index.ts:309-312` · function · ×0 files · ×0 uses

```ts
export async function readReportedFindings(repository: string, options: StoreOptions = {}): Promise<Finding[]>
```

The reported findings in the order added; `[]` when none was ever reported.

<a id="interface-reportAnswer"></a>

**`reportAnswer`** · `packages/memory-store/ts/exploration/index.ts:35` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/reported.ts`](reported.ts.md#interface-reportAnswer)

<a id="interface-requestCleanUp"></a>

**`requestCleanUp`** · `packages/memory-store/ts/exploration/index.ts:315-324` · function · ×0 files · ×0 uses

```ts
export async function requestCleanUp(repository: string, options: StoreOptions = {}): Promise<string>
```

Records a clean-up of all explorations of `repository` and answers its time; throws `refused` when one is not finished.

<a id="interface-requestedCleanUp"></a>

**`requestedCleanUp`** · `packages/memory-store/ts/exploration/index.ts:327-332` · function · ×0 files · ×0 uses

```ts
export async function requestedCleanUp(repository: string, options: StoreOptions = {}): Promise<string | null>
```

The time of the unfinished clean-up of `repository`, null without one.

<a id="interface-waitingForExplanation"></a>

**`waitingForExplanation`** · `packages/memory-store/ts/exploration/index.ts:29` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/explainer.ts`](explainer.ts.md#interface-waitingForExplanation)
