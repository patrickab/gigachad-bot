# `packages/memory-store/ts/exploration/index.ts`

Library through which many agents record, check and resolve problems found in one repository, and get a report of them.
Entry: Library `memory-store/exploration`

An exploration is one such search, with a goal and a yardstick for what counts. Agents write single findings through the finder's tool; programs that hold whole agent reports load them in bulk, and a caller marks findings resolved or opens them again. What agents notice while working on something else is kept in one more exploration per repository, named `reported`. An explainer, an agent that checks findings and explains them to a person, gets its request here and its answer is applied here (`explainer.ts`); what the app's Findings panel reads and dismisses (`panel.ts`) is published from here too. The library stores and renders, and starts no agent itself.

Consumes:
- The memory-store core for logs, role schemas and path checks, reached through the plugin kit
- The record rules, which are run before a proposal is stored and before an exploration is created
- The decisions what a report, an import or an explainer's answer does to the findings held, which it runs under the log's lock

Provides:
- The tool of the only role, finder: adds and lists findings; its list leaves out resolved findings unless `data.all` is true, shows the places of each and ends with unresolved and resolved counts per category
- Bulk adding in one append, all or nothing: repeated proposals are skipped, so the same report can be loaded twice
- A proposal that repeats a finding resolved as fixed or obsolete, itself or through its original, is added again as a new one; one repeating an open, rejected or dropped finding is skipped
- Applying an explainer's answer in one append, with the given findings it missed and the outcomes it refused
- Marking findings resolved as the user's (replacing an earlier resolution), leaving out those the caller's `isIncluded` refuses; an unknown id is refused
- Reopening a finding that is rejected or has a resolution of its own; a rejected one becomes proposed again
- One clean-up request per repository at a time, kept until it is finished
- A `not_found` error for an exploration that was not started; reading the reported findings then answers an empty list, and a clean-up counts as not requested
- `isCleanUpRunning` answers false for a repository name that cannot be a memory store
- Reporting one finding: the first report, non-empty import or clean-up request of a repository creates its log, parallel ones included
- Reporting, importing and requesting a clean-up for a repository folder name that cannot be a memory store throw `invalid_path` with the naming rule
- Importing findings from another source, each once by the id of its source record
- The Findings panel's reading, details and dismissal, re-exported from `panel.ts`

Invariants:
- A proposal sets no verdict and no resolution field
- A resolved finding is never due for judgement
- In bulk adding, two proposals with the same title, category and set of evidence places count as one finding; the finder's tool adds both
- A start is validated before its store is created, so a start with invalid fields leaves none behind
- A new finding field is not part of a proposal unless it is listed among the proposal fields
- Every read of the finding log, also the one a write decides on, gives findings in the present shape, whatever format their lines have
- The look-up for a repeated report and its write happen in one append under the log's lock

State:
- Per exploration a memory_store folder with `exploration.jsonl` (one item) and `findings.jsonl`
- The time of an unfinished clean-up request, on the item of the exploration `reported`

Facts:
- The date of a resolution is set here, in UTC
- `applyExplainerReport` recognises a clean-up report applied twice by `by`, so each run needs its own name
- Starting an exploration that already exists is refused; the first report takes that refusal for a parallel first report and goes on
- An import is one append per role, because an append carries one author: a faulty entry refuses its role's entries, those of roles written before stay
- The reader schema leaves the clean-up field out, because old explorations lack it and would show it as undefined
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
| [`resolveFindings`](#interface-resolveFindings) | function | ×3 | ×3 | Marks the findings `ids` resolved, all or none, their verdicts unchanged; a resolution one has already is replaced.… | `packages/memory-store/ts/exploration/index.ts:404-426` |
| [`applyExplainerReport`](#interface-applyExplainerReport) | function | ×2 | ×2 | Applies every usable outcome of `report` in one append; a report applied twice changes nothing the second time. `by`… | `packages/memory-store/ts/exploration/index.ts:377-391` |
| [`readFindings`](#interface-readFindings) | function | ×2 | ×4 | Every finding of a started exploration, in the order added. | `packages/memory-store/ts/exploration/index.ts:226-229` |
| [`startExploration`](#interface-startExploration) | function | ×2 | ×2 | Starts the exploration at the memory_store path `exploration`; throws `refused` when it exists already. | `packages/memory-store/ts/exploration/index.ts:193-204` |
| [`Evidence`](report-tool.ts.md#interface-Evidence) | re-export | ×1 | ×3 | from packages/memory-store/ts/exploration/report-tool.ts | `packages/memory-store/ts/exploration/index.ts:52` |
| [`ExplainerReport`](explainer.ts.md#interface-ExplainerReport) | re-export | ×1 | ×1 | from packages/memory-store/ts/exploration/explainer.ts | `packages/memory-store/ts/exploration/index.ts:50` |
| [`ExplainerRun`](explainer.ts.md#interface-ExplainerRun) | re-export | ×1 | ×2 | from packages/memory-store/ts/exploration/explainer.ts | `packages/memory-store/ts/exploration/index.ts:50` |
| [`Explanation`](records.ts.md#interface-Explanation) | re-export | ×1 | ×2 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:46` |
| [`ExplorationStart`](#interface-ExplorationStart) | type | ×1 | ×1 |  | `packages/memory-store/ts/exploration/index.ts:63` |
| [`FindingOutcome`](explainer.ts.md#interface-FindingOutcome) | re-export | ×1 | ×2 | from packages/memory-store/ts/exploration/explainer.ts | `packages/memory-store/ts/exploration/index.ts:50` |
| [`FindingReport`](report-tool.ts.md#interface-FindingReport) | re-export | ×1 | ×5 | from packages/memory-store/ts/exploration/report-tool.ts | `packages/memory-store/ts/exploration/index.ts:52` |
| [`REPORTED_EXPLORATION`](reported.ts.md#interface-REPORTED_EXPLORATION) | re-export | ×1 | ×2 | from packages/memory-store/ts/exploration/reported.ts | `packages/memory-store/ts/exploration/index.ts:54` |
| [`ReportSource`](reported.ts.md#interface-ReportSource) | re-export | ×1 | ×2 | from packages/memory-store/ts/exploration/reported.ts | `packages/memory-store/ts/exploration/index.ts:54` |
| [`Resolution`](#interface-Resolution) | interface | ×1 | ×1 | What a caller says to resolve findings; the date of the marking is set here. | `packages/memory-store/ts/exploration/index.ts:67-72` |
| [`addFindings`](#interface-addFindings) | function | ×1 | ×1 | Adds `proposals` in one append, all or nothing, and answers those added. One whose title, category and places of… | `packages/memory-store/ts/exploration/index.ts:236-256` |
| [`explainerBrief`](#interface-explainerBrief) | function | ×1 | ×1 | The agent's whole request: instructions, the given findings in full, one line per other open finding of that log. | `packages/memory-store/ts/exploration/index.ts:366-368` |
| [`explorationTool`](#interface-explorationTool) | function | ×1 | ×1 | The tool `exploration` through which an agent of `role` works on a started exploration. | `packages/memory-store/ts/exploration/index.ts:207-210` |
| [`isCleanUpRunning`](#interface-isCleanUpRunning) | function | ×1 | ×1 | Whether a clean-up is requested and not finished; one small read, for a panel that asks every few seconds. | `packages/memory-store/ts/exploration/index.ts:360-363` |
| [`isJudgementDue`](records.ts.md#interface-isJudgementDue) | re-export | ×1 | ×1 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:45` |
| [`leftToCleanUp`](explainer.ts.md#interface-leftToCleanUp) | re-export | ×1 | ×1 | from packages/memory-store/ts/exploration/explainer.ts | `packages/memory-store/ts/exploration/index.ts:49` |
| [`listExplorations`](#interface-listExplorations) | function | ×1 | ×1 | The paths of the explorations kept for `repository`, a memory_store's name, the last changed first; with `sessions`… | `packages/memory-store/ts/exploration/index.ts:164-190` |
| [`recordExplainFailure`](#interface-recordExplainFailure) | function | ×1 | ×1 | Adds one failure to those of `run.ids` that are still open and unexplained; nothing for a clean-up. | `packages/memory-store/ts/exploration/index.ts:394-398` |
| [`renderOverview`](#interface-renderOverview) | function | ×1 | ×1 | The short form of a started exploration as Markdown: open findings by priority, then what is not checked, was closed or… | `packages/memory-store/ts/exploration/index.ts:458-461` |
| [`renderReport`](#interface-renderReport) | function | ×1 | ×1 | The report of a started exploration as Markdown: its open findings, with `all` the resolved ones too. | `packages/memory-store/ts/exploration/index.ts:452-455` |
| [`reopenFindings`](#interface-reopenFindings) | function | ×1 | ×1 | Opens the findings `ids` again, all or none, and marks them so that no explainer closes them again. Takes a resolution… | `packages/memory-store/ts/exploration/index.ts:432-439` |
| [`reportFinding`](#interface-reportFinding) | function | ×1 | ×2 | Stores what an agent noticed in `repository`, or counts it as one more sighting of the finding it repeats. | `packages/memory-store/ts/exploration/index.ts:290-306` |
| [`reportedPath`](#interface-reportedPath) | constant | ×1 | ×1 |  | `packages/memory-store/ts/exploration/index.ts:258` |
| [`COMPLEXITY_SCALE`](records.ts.md#interface-COMPLEXITY_SCALE) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:45` |
| [`CategoryNumbers`](reported.ts.md#interface-CategoryNumbers) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/reported.ts | `packages/memory-store/ts/exploration/index.ts:54` |
| [`EXPLORATION_CATEGORIES`](records.ts.md#interface-EXPLORATION_CATEGORIES) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:45` |
| [`ExplainFailure`](records.ts.md#interface-ExplainFailure) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:46` |
| [`ExplainerRunKind`](explainer.ts.md#interface-ExplainerRunKind) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/explainer.ts | `packages/memory-store/ts/exploration/index.ts:50` |
| [`ExplanationState`](explainer.ts.md#interface-ExplanationState) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/explainer.ts | `packages/memory-store/ts/exploration/index.ts:50` |
| [`Exploration`](records.ts.md#interface-Exploration) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:46` |
| [`ExplorationRole`](#interface-ExplorationRole) | type | ×0 | ×0 | A finder adds and lists findings. | `packages/memory-store/ts/exploration/index.ts:62` |
| [`Finding`](records.ts.md#interface-Finding) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:46` |
| [`FindingDetails`](panel.ts.md#interface-FindingDetails) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/panel.ts | `packages/memory-store/ts/exploration/index.ts:57` |
| [`FindingHead`](panel.ts.md#interface-FindingHead) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/panel.ts | `packages/memory-store/ts/exploration/index.ts:57` |
| [`FindingProposal`](#interface-FindingProposal) | type | ×0 | ×0 | What a finder says about a finding; its verdict comes later. | `packages/memory-store/ts/exploration/index.ts:65` |
| [`FindingRef`](panel.ts.md#interface-FindingRef) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/panel.ts | `packages/memory-store/ts/exploration/index.ts:57` |
| [`FindingSection`](panel.ts.md#interface-FindingSection) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/panel.ts | `packages/memory-store/ts/exploration/index.ts:58` |
| [`FindingsPanel`](panel.ts.md#interface-FindingsPanel) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/panel.ts | `packages/memory-store/ts/exploration/index.ts:58` |
| [`GAIN_SCALE`](records.ts.md#interface-GAIN_SCALE) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:45` |
| [`IMPACTS`](report-tool.ts.md#interface-IMPACTS) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/report-tool.ts | `packages/memory-store/ts/exploration/index.ts:52` |
| [`ImportedFinding`](reported.ts.md#interface-ImportedFinding) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/reported.ts | `packages/memory-store/ts/exploration/index.ts:54` |
| [`LEVELS`](records.ts.md#interface-LEVELS) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:45` |
| [`Level`](records.ts.md#interface-Level) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:46` |
| [`MAX_CLEANED_TOGETHER`](explainer.ts.md#interface-MAX_CLEANED_TOGETHER) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/explainer.ts | `packages/memory-store/ts/exploration/index.ts:49` |
| [`MAX_EXPLAINED_TOGETHER`](explainer.ts.md#interface-MAX_EXPLAINED_TOGETHER) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/explainer.ts | `packages/memory-store/ts/exploration/index.ts:49` |
| [`PanelRequest`](panel.ts.md#interface-PanelRequest) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/panel.ts | `packages/memory-store/ts/exploration/index.ts:58` |
| [`PanelSection`](panel.ts.md#interface-PanelSection) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/panel.ts | `packages/memory-store/ts/exploration/index.ts:58` |
| [`RESOLUTIONS`](records.ts.md#interface-RESOLUTIONS) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:45` |
| [`ReportOutcome`](reported.ts.md#interface-ReportOutcome) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/reported.ts | `packages/memory-store/ts/exploration/index.ts:54` |
| [`STATUSES`](records.ts.md#interface-STATUSES) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:45` |
| [`Sighting`](records.ts.md#interface-Sighting) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:46` |
| [`Solution`](records.ts.md#interface-Solution) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:46` |
| [`categoryNumbers`](reported.ts.md#interface-categoryNumbers) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/reported.ts | `packages/memory-store/ts/exploration/index.ts:54` |
| [`dismissFindings`](panel.ts.md#interface-dismissFindings) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/panel.ts | `packages/memory-store/ts/exploration/index.ts:57` |
| [`explanationState`](explainer.ts.md#interface-explanationState) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/explainer.ts | `packages/memory-store/ts/exploration/index.ts:49` |
| [`findingProposal`](#interface-findingProposal) | function | ×0 | ×0 | `data` as a proposal with its evidence as checked, a missing `area` as "" and a missing `boundary` as []; throws… | `packages/memory-store/ts/exploration/index.ts:213-223` |
| [`finishCleanUp`](#interface-finishCleanUp) | function | ×0 | ×0 | Takes the request of a clean-up away; changes nothing without one. | `packages/memory-store/ts/exploration/index.ts:351-357` |
| [`importFindings`](#interface-importFindings) | function | ×0 | ×0 | Adds those whose `imported_from` the log does not hold yet, in one append per role; never counted as duplicates of each… | `packages/memory-store/ts/exploration/index.ts:309-322` |
| [`isClosedByExplainer`](explainer.ts.md#interface-isClosedByExplainer) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/explainer.ts | `packages/memory-store/ts/exploration/index.ts:49` |
| [`isResolved`](records.ts.md#interface-isResolved) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:45` |
| [`outdatedFindings`](reported.ts.md#interface-outdatedFindings) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/reported.ts | `packages/memory-store/ts/exploration/index.ts:54` |
| [`parseExplainerReport`](explainer.ts.md#interface-parseExplainerReport) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/explainer.ts | `packages/memory-store/ts/exploration/index.ts:49` |
| [`placesLine`](records.ts.md#interface-placesLine) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:45` |
| [`readFindingDetails`](panel.ts.md#interface-readFindingDetails) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/panel.ts | `packages/memory-store/ts/exploration/index.ts:57` |
| [`readFindingsPanel`](panel.ts.md#interface-readFindingsPanel) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/panel.ts | `packages/memory-store/ts/exploration/index.ts:57` |
| [`readReportedFindings`](#interface-readReportedFindings) | function | ×0 | ×0 | The reported findings in log order; `[]` when none was ever reported. | `packages/memory-store/ts/exploration/index.ts:325-329` |
| [`reportAnswer`](reported.ts.md#interface-reportAnswer) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/reported.ts | `packages/memory-store/ts/exploration/index.ts:54` |
| [`requestCleanUp`](#interface-requestCleanUp) | function | ×0 | ×0 | Records a clean-up of all explorations of `repository` and answers its time; throws `refused` when one is not finished. | `packages/memory-store/ts/exploration/index.ts:332-341` |
| [`requestedCleanUp`](#interface-requestedCleanUp) | function | ×0 | ×0 | The time of the unfinished clean-up of `repository`, null without one. | `packages/memory-store/ts/exploration/index.ts:344-348` |
| [`waitingForExplanation`](explainer.ts.md#interface-waitingForExplanation) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/explainer.ts | `packages/memory-store/ts/exploration/index.ts:49` |

<a id="interface-resolveFindings"></a>

**`resolveFindings`** · `packages/memory-store/ts/exploration/index.ts:404-426` · function · ×3 files · ×3 uses

```ts
export async function resolveFindings(
  exploration: string,
  ids: readonly string[],
  resolution: Resolution,
  by: string,
  { isIncluded = () => true, ...options }: StoreOptions & { isIncluded?: (finding: Finding) => boolean } = {},
): Promise<void>
```

Marks the findings `ids` resolved, all or none, their verdicts unchanged; a resolution one has already is replaced.
With `isIncluded` those it refuses are left as they are.

<a id="interface-applyExplainerReport"></a>

**`applyExplainerReport`** · `packages/memory-store/ts/exploration/index.ts:377-391` · function · ×2 files · ×2 uses

```ts
export async function applyExplainerReport(
  run: ExplainerRun,
  report: ExplainerReport,
  by: string,
  options: StoreOptions = {},
): Promise<{ missed: UnusedOutcome[]; refused: UnusedOutcome[] }>
```

Applies every usable outcome of `report` in one append; a report applied twice changes nothing the second time.
`by` names the run, so give each run its own: a second clean-up report under the same name does not count as a new check.

- `missed`: the given findings still without an outcome
- `refused`: the outcomes on other findings that were not applied

<a id="interface-readFindings"></a>

**`readFindings`** · `packages/memory-store/ts/exploration/index.ts:226-229` · function · ×2 files · ×4 uses

```ts
export async function readFindings(exploration: string, options: StoreOptions = {}): Promise<Finding[]>
```

Every finding of a started exploration, in the order added.

<a id="interface-startExploration"></a>

**`startExploration`** · `packages/memory-store/ts/exploration/index.ts:193-204` · function · ×2 files · ×2 uses

```ts
export async function startExploration(exploration: string, start: ExplorationStart, options: StoreOptions = {}): Promise<void>
```

Starts the exploration at the memory_store path `exploration`; throws `refused` when it exists already.

<a id="interface-Evidence"></a>

**`Evidence`** · `packages/memory-store/ts/exploration/index.ts:52` · re-export · ×1 files · ×3 uses

Defined in [`packages/memory-store/ts/exploration/report-tool.ts`](report-tool.ts.md#interface-Evidence)

<a id="interface-ExplainerReport"></a>

**`ExplainerReport`** · `packages/memory-store/ts/exploration/index.ts:50` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/exploration/explainer.ts`](explainer.ts.md#interface-ExplainerReport)

<a id="interface-ExplainerRun"></a>

**`ExplainerRun`** · `packages/memory-store/ts/exploration/index.ts:50` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/exploration/explainer.ts`](explainer.ts.md#interface-ExplainerRun)

<a id="interface-Explanation"></a>

**`Explanation`** · `packages/memory-store/ts/exploration/index.ts:46` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-Explanation)

<a id="interface-ExplorationStart"></a>

**`ExplorationStart`** · `packages/memory-store/ts/exploration/index.ts:63` · type · ×1 files · ×1 uses

```ts
export type ExplorationStart
```

<a id="interface-FindingOutcome"></a>

**`FindingOutcome`** · `packages/memory-store/ts/exploration/index.ts:50` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/exploration/explainer.ts`](explainer.ts.md#interface-FindingOutcome)

<a id="interface-FindingReport"></a>

**`FindingReport`** · `packages/memory-store/ts/exploration/index.ts:52` · re-export · ×1 files · ×5 uses

Defined in [`packages/memory-store/ts/exploration/report-tool.ts`](report-tool.ts.md#interface-FindingReport)

<a id="interface-REPORTED_EXPLORATION"></a>

**`REPORTED_EXPLORATION`** · `packages/memory-store/ts/exploration/index.ts:54` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/exploration/reported.ts`](reported.ts.md#interface-REPORTED_EXPLORATION)

<a id="interface-ReportSource"></a>

**`ReportSource`** · `packages/memory-store/ts/exploration/index.ts:54` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/exploration/reported.ts`](reported.ts.md#interface-ReportSource)

<a id="interface-Resolution"></a>

**`Resolution`** · `packages/memory-store/ts/exploration/index.ts:67-72` · interface · ×1 files · ×1 uses

```ts
export interface Resolution
```

What a caller says to resolve findings; the date of the marking is set here.

<a id="interface-addFindings"></a>

**`addFindings`** · `packages/memory-store/ts/exploration/index.ts:236-256` · function · ×1 files · ×1 uses

```ts
export async function addFindings(
  exploration: string,
  proposals: readonly FindingProposal[],
  by: string,
  options: StoreOptions = {},
): Promise<Finding[]>
```

Adds `proposals` in one append, all or nothing, and answers those added.
One whose title, category and places of evidence a held finding has already is skipped, so a report can be loaded twice;
a held one resolved as fixed or obsolete does not count.

<a id="interface-explainerBrief"></a>

**`explainerBrief`** · `packages/memory-store/ts/exploration/index.ts:366-368` · function · ×1 files · ×1 uses

```ts
export async function explainerBrief(run: ExplainerRun, options: StoreOptions = {}): Promise<string>
```

The agent's whole request: instructions, the given findings in full, one line per other open finding of that log.

<a id="interface-explorationTool"></a>

**`explorationTool`** · `packages/memory-store/ts/exploration/index.ts:207-210` · function · ×1 files · ×1 uses

```ts
export async function explorationTool(exploration: string, role: ExplorationRole, options: StoreOptions = {}): Promise<RecordTool>
```

The tool `exploration` through which an agent of `role` works on a started exploration.

<a id="interface-isCleanUpRunning"></a>

**`isCleanUpRunning`** · `packages/memory-store/ts/exploration/index.ts:360-363` · function · ×1 files · ×1 uses

```ts
export async function isCleanUpRunning(repository: string, options: StoreOptions = {}): Promise<boolean>
```

Whether a clean-up is requested and not finished; one small read, for a panel that asks every few seconds.

<a id="interface-isJudgementDue"></a>

**`isJudgementDue`** · `packages/memory-store/ts/exploration/index.ts:45` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-isJudgementDue)

<a id="interface-leftToCleanUp"></a>

**`leftToCleanUp`** · `packages/memory-store/ts/exploration/index.ts:49` · re-export · ×1 files · ×1 uses

Defined in [`packages/memory-store/ts/exploration/explainer.ts`](explainer.ts.md#interface-leftToCleanUp)

<a id="interface-listExplorations"></a>

**`listExplorations`** · `packages/memory-store/ts/exploration/index.ts:164-190` · function · ×1 files · ×1 uses

```ts
export async function listExplorations(repository: string, { sessions, ...options }: StoreOptions & SessionScope = {}): Promise<string[]>
```

The paths of the explorations kept for `repository`, a memory_store's name, the last changed first; with `sessions` only those holding a finding of one, an unreadable one left out.

<a id="interface-recordExplainFailure"></a>

**`recordExplainFailure`** · `packages/memory-store/ts/exploration/index.ts:394-398` · function · ×1 files · ×1 uses

```ts
export async function recordExplainFailure(run: ExplainerRun, reason: string, by: string, options: StoreOptions = {}): Promise<void>
```

Adds one failure to those of `run.ids` that are still open and unexplained; nothing for a clean-up.

<a id="interface-renderOverview"></a>

**`renderOverview`** · `packages/memory-store/ts/exploration/index.ts:458-461` · function · ×1 files · ×1 uses

```ts
export async function renderOverview(exploration: string, { sessions, ...options }: StoreOptions & SessionScope = {}): Promise<string>
```

The short form of a started exploration as Markdown: open findings by priority, then what is not checked, was closed or settled; with `sessions` only theirs.

<a id="interface-renderReport"></a>

**`renderReport`** · `packages/memory-store/ts/exploration/index.ts:452-455` · function · ×1 files · ×1 uses

```ts
export async function renderReport(exploration: string, options: StoreOptions & { all?: boolean } = {}): Promise<string>
```

The report of a started exploration as Markdown: its open findings, with `all` the resolved ones too.

<a id="interface-reopenFindings"></a>

**`reopenFindings`** · `packages/memory-store/ts/exploration/index.ts:432-439` · function · ×1 files · ×1 uses

```ts
export async function reopenFindings(exploration: string, ids: readonly string[], by: string, options: StoreOptions = {}): Promise<void>
```

Opens the findings `ids` again, all or none, and marks them so that no explainer closes them again.
Takes a resolution away and makes a rejected finding proposed; throws `refused` for one that has neither.

<a id="interface-reportFinding"></a>

**`reportFinding`** · `packages/memory-store/ts/exploration/index.ts:290-306` · function · ×1 files · ×2 uses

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

**`reportedPath`** · `packages/memory-store/ts/exploration/index.ts:258` · constant · ×1 files · ×1 uses

```ts
export const reportedPath
```

<a id="interface-COMPLEXITY_SCALE"></a>

**`COMPLEXITY_SCALE`** · `packages/memory-store/ts/exploration/index.ts:45` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-COMPLEXITY_SCALE)

<a id="interface-CategoryNumbers"></a>

**`CategoryNumbers`** · `packages/memory-store/ts/exploration/index.ts:54` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/reported.ts`](reported.ts.md#interface-CategoryNumbers)

<a id="interface-EXPLORATION_CATEGORIES"></a>

**`EXPLORATION_CATEGORIES`** · `packages/memory-store/ts/exploration/index.ts:45` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-EXPLORATION_CATEGORIES)

<a id="interface-ExplainFailure"></a>

**`ExplainFailure`** · `packages/memory-store/ts/exploration/index.ts:46` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-ExplainFailure)

<a id="interface-ExplainerRunKind"></a>

**`ExplainerRunKind`** · `packages/memory-store/ts/exploration/index.ts:50` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/explainer.ts`](explainer.ts.md#interface-ExplainerRunKind)

<a id="interface-ExplanationState"></a>

**`ExplanationState`** · `packages/memory-store/ts/exploration/index.ts:50` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/explainer.ts`](explainer.ts.md#interface-ExplanationState)

<a id="interface-Exploration"></a>

**`Exploration`** · `packages/memory-store/ts/exploration/index.ts:46` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-Exploration)

<a id="interface-ExplorationRole"></a>

**`ExplorationRole`** · `packages/memory-store/ts/exploration/index.ts:62` · type · ×0 files · ×0 uses

```ts
export type ExplorationRole
```

A finder adds and lists findings.

<a id="interface-Finding"></a>

**`Finding`** · `packages/memory-store/ts/exploration/index.ts:46` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-Finding)

<a id="interface-FindingDetails"></a>

**`FindingDetails`** · `packages/memory-store/ts/exploration/index.ts:57` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/panel.ts`](panel.ts.md#interface-FindingDetails)

<a id="interface-FindingHead"></a>

**`FindingHead`** · `packages/memory-store/ts/exploration/index.ts:57` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/panel.ts`](panel.ts.md#interface-FindingHead)

<a id="interface-FindingProposal"></a>

**`FindingProposal`** · `packages/memory-store/ts/exploration/index.ts:65` · type · ×0 files · ×0 uses

```ts
export type FindingProposal
```

What a finder says about a finding; its verdict comes later.

<a id="interface-FindingRef"></a>

**`FindingRef`** · `packages/memory-store/ts/exploration/index.ts:57` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/panel.ts`](panel.ts.md#interface-FindingRef)

<a id="interface-FindingSection"></a>

**`FindingSection`** · `packages/memory-store/ts/exploration/index.ts:58` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/panel.ts`](panel.ts.md#interface-FindingSection)

<a id="interface-FindingsPanel"></a>

**`FindingsPanel`** · `packages/memory-store/ts/exploration/index.ts:58` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/panel.ts`](panel.ts.md#interface-FindingsPanel)

<a id="interface-GAIN_SCALE"></a>

**`GAIN_SCALE`** · `packages/memory-store/ts/exploration/index.ts:45` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-GAIN_SCALE)

<a id="interface-IMPACTS"></a>

**`IMPACTS`** · `packages/memory-store/ts/exploration/index.ts:52` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/report-tool.ts`](report-tool.ts.md#interface-IMPACTS)

<a id="interface-ImportedFinding"></a>

**`ImportedFinding`** · `packages/memory-store/ts/exploration/index.ts:54` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/reported.ts`](reported.ts.md#interface-ImportedFinding)

<a id="interface-LEVELS"></a>

**`LEVELS`** · `packages/memory-store/ts/exploration/index.ts:45` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-LEVELS)

<a id="interface-Level"></a>

**`Level`** · `packages/memory-store/ts/exploration/index.ts:46` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-Level)

<a id="interface-MAX_CLEANED_TOGETHER"></a>

**`MAX_CLEANED_TOGETHER`** · `packages/memory-store/ts/exploration/index.ts:49` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/explainer.ts`](explainer.ts.md#interface-MAX_CLEANED_TOGETHER)

<a id="interface-MAX_EXPLAINED_TOGETHER"></a>

**`MAX_EXPLAINED_TOGETHER`** · `packages/memory-store/ts/exploration/index.ts:49` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/explainer.ts`](explainer.ts.md#interface-MAX_EXPLAINED_TOGETHER)

<a id="interface-PanelRequest"></a>

**`PanelRequest`** · `packages/memory-store/ts/exploration/index.ts:58` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/panel.ts`](panel.ts.md#interface-PanelRequest)

<a id="interface-PanelSection"></a>

**`PanelSection`** · `packages/memory-store/ts/exploration/index.ts:58` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/panel.ts`](panel.ts.md#interface-PanelSection)

<a id="interface-RESOLUTIONS"></a>

**`RESOLUTIONS`** · `packages/memory-store/ts/exploration/index.ts:45` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-RESOLUTIONS)

<a id="interface-ReportOutcome"></a>

**`ReportOutcome`** · `packages/memory-store/ts/exploration/index.ts:54` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/reported.ts`](reported.ts.md#interface-ReportOutcome)

<a id="interface-STATUSES"></a>

**`STATUSES`** · `packages/memory-store/ts/exploration/index.ts:45` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-STATUSES)

<a id="interface-Sighting"></a>

**`Sighting`** · `packages/memory-store/ts/exploration/index.ts:46` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-Sighting)

<a id="interface-Solution"></a>

**`Solution`** · `packages/memory-store/ts/exploration/index.ts:46` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-Solution)

<a id="interface-categoryNumbers"></a>

**`categoryNumbers`** · `packages/memory-store/ts/exploration/index.ts:54` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/reported.ts`](reported.ts.md#interface-categoryNumbers)

<a id="interface-dismissFindings"></a>

**`dismissFindings`** · `packages/memory-store/ts/exploration/index.ts:57` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/panel.ts`](panel.ts.md#interface-dismissFindings)

<a id="interface-explanationState"></a>

**`explanationState`** · `packages/memory-store/ts/exploration/index.ts:49` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/explainer.ts`](explainer.ts.md#interface-explanationState)

<a id="interface-findingProposal"></a>

**`findingProposal`** · `packages/memory-store/ts/exploration/index.ts:213-223` · function · ×0 files · ×0 uses

```ts
export function findingProposal(data: unknown): FindingProposal
```

`data` as a proposal with its evidence as checked, a missing `area` as "" and a missing `boundary` as []; throws `invalid` naming the field that breaks a rule of the record.

<a id="interface-finishCleanUp"></a>

**`finishCleanUp`** · `packages/memory-store/ts/exploration/index.ts:351-357` · function · ×0 files · ×0 uses

```ts
export async function finishCleanUp(repository: string, options: StoreOptions = {}): Promise<void>
```

Takes the request of a clean-up away; changes nothing without one.

<a id="interface-importFindings"></a>

**`importFindings`** · `packages/memory-store/ts/exploration/index.ts:309-322` · function · ×0 files · ×0 uses

```ts
export async function importFindings(
  repository: string,
  findings: ImportedFinding[],
  options: StoreOptions = {},
): Promise<{ imported: number; skipped: number }>
```

Adds those whose `imported_from` the log does not hold yet, in one append per role; never counted as duplicates of each other.

<a id="interface-isClosedByExplainer"></a>

**`isClosedByExplainer`** · `packages/memory-store/ts/exploration/index.ts:49` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/explainer.ts`](explainer.ts.md#interface-isClosedByExplainer)

<a id="interface-isResolved"></a>

**`isResolved`** · `packages/memory-store/ts/exploration/index.ts:45` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-isResolved)

<a id="interface-outdatedFindings"></a>

**`outdatedFindings`** · `packages/memory-store/ts/exploration/index.ts:54` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/reported.ts`](reported.ts.md#interface-outdatedFindings)

<a id="interface-parseExplainerReport"></a>

**`parseExplainerReport`** · `packages/memory-store/ts/exploration/index.ts:49` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/explainer.ts`](explainer.ts.md#interface-parseExplainerReport)

<a id="interface-placesLine"></a>

**`placesLine`** · `packages/memory-store/ts/exploration/index.ts:45` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-placesLine)

<a id="interface-readFindingDetails"></a>

**`readFindingDetails`** · `packages/memory-store/ts/exploration/index.ts:57` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/panel.ts`](panel.ts.md#interface-readFindingDetails)

<a id="interface-readFindingsPanel"></a>

**`readFindingsPanel`** · `packages/memory-store/ts/exploration/index.ts:57` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/panel.ts`](panel.ts.md#interface-readFindingsPanel)

<a id="interface-readReportedFindings"></a>

**`readReportedFindings`** · `packages/memory-store/ts/exploration/index.ts:325-329` · function · ×0 files · ×0 uses

```ts
export async function readReportedFindings(repository: string, options: StoreOptions = {}): Promise<Finding[]>
```

The reported findings in log order; `[]` when none was ever reported.

<a id="interface-reportAnswer"></a>

**`reportAnswer`** · `packages/memory-store/ts/exploration/index.ts:54` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/reported.ts`](reported.ts.md#interface-reportAnswer)

<a id="interface-requestCleanUp"></a>

**`requestCleanUp`** · `packages/memory-store/ts/exploration/index.ts:332-341` · function · ×0 files · ×0 uses

```ts
export async function requestCleanUp(repository: string, options: StoreOptions = {}): Promise<string>
```

Records a clean-up of all explorations of `repository` and answers its time; throws `refused` when one is not finished.

<a id="interface-requestedCleanUp"></a>

**`requestedCleanUp`** · `packages/memory-store/ts/exploration/index.ts:344-348` · function · ×0 files · ×0 uses

```ts
export async function requestedCleanUp(repository: string, options: StoreOptions = {}): Promise<string | null>
```

The time of the unfinished clean-up of `repository`, null without one.

<a id="interface-waitingForExplanation"></a>

**`waitingForExplanation`** · `packages/memory-store/ts/exploration/index.ts:49` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/explainer.ts`](explainer.ts.md#interface-waitingForExplanation)
