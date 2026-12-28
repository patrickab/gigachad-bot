# `packages/memory-store/ts/exploration`

Lets many agents record, check and explain problems they find in a repository, and shows them as a report or a panel.

An exploration is one search through a repository with a goal and a yardstick for what counts; a finding is one problem it turned up, with the lines or commands that show it, proposed first and then confirmed, rejected or marked a duplicate. Finders add findings through a generated agent tool or the shell command `memory-store exploration`. A program that holds agents' whole reports loads findings in batches instead. Beside its verdict a finding can later be marked resolved (fixed, obsolete or dropped) and opened again, through the library or the command.

Starting an exploration creates its memory store, or uses one that is already there, and writes the log for the goal; the log for the findings begins with the first finding. `index.ts` gives the finder its tool and offers the batch functions, which can take the same report twice without adding or changing anything (except that a finding since resolved as fixed or obsolete is added again), and the resolution functions; `cli.ts` is the command line. Writes pass the rules in `records.ts`: a batch of new findings is refused whole when one of them breaks a rule. What an agent gives is shaped by the answer contracts of the `agent-definitions` package: an explainer's answer that does not fit its contract is refused whole, while the outcomes of a fitting one are applied or left out each on its own. Findings stored in an older format keep their lines and are read in the present shape. `report.ts` turns the logs' current state into Markdown, by default without resolved findings in the report, and contains the model-written texts so that they cannot change the structure around them.

What agents notice while working on something else is kept in one more exploration per repository, named `reported`, which the first report or clean-up request creates. `report-tool.ts` defines the tool `report_finding` for it and checks a repository's own categories; it stores nothing and is published on its own, so that any program can offer the tool. `reported.ts` then decides under the log's lock whether a report is a new finding or one more sighting of one held, and computes from the log the numbers per category and which findings are outdated. A repeat of a dropped or rejected finding is answered with the reason and stays closed.

An explainer is a read-only agent that checks findings in the code, rates them and explains the critical and high ones to a person who does not know the code; it is the one that gives findings their verdicts. `explainer.ts` decides which reported findings wait for one, words its request, reads its answer (a typed value, else a JSON block of its report) and decides what each outcome does; `index.ts` stores that under the log's lock and keeps a requested clean-up, the second look at all findings of a repository, on the exploration `reported`. Whoever runs the agent keeps the queue; a person or agent with a shell can also run one through `cli.ts`. A finding the user reopened is never closed or merged into another one by it.

`panel.ts` answers what the app's Findings panel shows of a repository's explorations, in sections whose order and scope it alone decides, and dismisses findings from there. Of each finding it tells whether it is explained, waits or could not be explained; what the explainer closed stands in a section of its own with the reason, and a requested clean-up shows as running.

## Parent

- [`packages/memory-store/ts/`](../ts.md)

## Contents

| Name                                              | Description |
| ------------------------------------------------- | --- |
| [`cli.ts`](exploration/cli.ts.md)                 | The `memory-store exploration` command: record problems found in a repository, explain, settle and report them. |
| [`explainer.ts`](exploration/explainer.ts.md)     | Words the request to the explainer agent, reads its answer and decides what that does to the findings. |
| [`index.ts`](exploration/index.ts.md)             | Library through which many agents record, check and resolve problems found in one repository, and get a report of them. |
| [`panel.ts`](exploration/panel.ts.md)             | Decides what the Findings panel shows of a repository's recorded problems, and dismisses findings. |
| [`records.ts`](exploration/records.ts.md)         | Defines what an exploration and a finding consist of, and the rules a finding, its verdict and resolution must keep. |
| [`report-tool.ts`](exploration/report-tool.ts.md) | Defines the `report_finding` tool: its categories, parameter schema and the checks of a call's arguments. |
| [`report.ts`](exploration/report.ts.md)           | Renders the findings of a repository search as a Markdown report and as a short overview to decide from. |
| [`reported.ts`](exploration/reported.ts.md)       | Decides what a finding reported during other work does to those already held, and which findings are outdated. |

## Entry points

- [`packages/memory-store/ts/exploration/index.ts`](exploration/index.ts.md) — Library `memory-store/exploration`

## Imports from

- [`packages/memory-store/ts/`](../ts.md)

## Imported by

- [`factory/`](../../../factory.md)
- [`packages/memory-store/ts/cli/`](cli.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EXPLORATION_OPTIONS`](exploration/cli.ts.md#interface-EXPLORATION_OPTIONS) | constant | ×1 | ×1 |  | `packages/memory-store/ts/exploration/cli.ts:44-57` |
| [`Evidence`](exploration/report-tool.ts.md#interface-Evidence) | re-export | ×1 | ×3 | from packages/memory-store/ts/exploration/report-tool.ts | `packages/memory-store/ts/exploration/index.ts:32` |
| [`Evidence`](exploration/report-tool.ts.md#interface-Evidence) | type | ×1 | ×3 |  | `packages/memory-store/ts/exploration/report-tool.ts:18` |
| [`Explanation`](exploration/records.ts.md#interface-Explanation) | re-export | ×1 | ×2 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:26` |
| [`Explanation`](exploration/records.ts.md#interface-Explanation) | type | ×1 | ×2 | A finding in plain words, for a person who does not know the code. | `packages/memory-store/ts/exploration/records.ts:31` |
| [`FindingOutcome`](exploration/explainer.ts.md#interface-FindingOutcome) | type | ×1 | ×2 | An optional field that is null is the same as one left out. | `packages/memory-store/ts/exploration/explainer.ts:34` |
| [`FindingOutcome`](exploration/explainer.ts.md#interface-FindingOutcome) | re-export | ×1 | ×2 | from packages/memory-store/ts/exploration/explainer.ts | `packages/memory-store/ts/exploration/index.ts:30` |
| [`FindingReport`](exploration/report-tool.ts.md#interface-FindingReport) | re-export | ×1 | ×5 | from packages/memory-store/ts/exploration/report-tool.ts | `packages/memory-store/ts/exploration/index.ts:32` |
| [`FindingReport`](exploration/report-tool.ts.md#interface-FindingReport) | type | ×1 | ×5 |  | `packages/memory-store/ts/exploration/report-tool.ts:20` |
| [`REPORTED_EXPLORATION`](exploration/reported.ts.md#interface-REPORTED_EXPLORATION) | re-export | ×1 | ×2 | from packages/memory-store/ts/exploration/reported.ts | `packages/memory-store/ts/exploration/index.ts:35` |
| [`REPORTED_EXPLORATION`](exploration/reported.ts.md#interface-REPORTED_EXPLORATION) | constant | ×1 | ×2 | The name of the exploration that holds a repository's reported findings. | `packages/memory-store/ts/exploration/reported.ts:11` |
| [`ReportSource`](exploration/reported.ts.md#interface-ReportSource) | re-export | ×1 | ×2 | from packages/memory-store/ts/exploration/reported.ts | `packages/memory-store/ts/exploration/index.ts:35` |
| [`ReportSource`](exploration/reported.ts.md#interface-ReportSource) | interface | ×1 | ×2 | Where a report comes from, set by the program that takes it, never by the agent. | `packages/memory-store/ts/exploration/reported.ts:14-23` |
| [`addFindings`](exploration/index.ts.md#interface-addFindings) | function | ×1 | ×1 | Adds `proposals`, all or none, and answers those added. One whose title, category and places of evidence a held finding… | `packages/memory-store/ts/exploration/index.ts:230-250` |
| [`applyExplainerReport`](exploration/index.ts.md#interface-applyExplainerReport) | function | ×1 | ×1 | Applies every usable outcome of `report`, an `ExplainerReport`; throws `invalid` for one of another shape. `by` names… | `packages/memory-store/ts/exploration/index.ts:367-381` |
| [`recordExplainFailure`](exploration/index.ts.md#interface-recordExplainFailure) | function | ×1 | ×1 | Adds one failure to those of `run.ids` that are still open and unexplained; nothing for a clean-up. | `packages/memory-store/ts/exploration/index.ts:384-388` |
| [`reportFinding`](exploration/index.ts.md#interface-reportFinding) | function | ×1 | ×2 | Stores what an agent noticed in `repository`, or counts it as one more sighting of the finding it repeats. | `packages/memory-store/ts/exploration/index.ts:284-300` |
| [`resolveFindings`](exploration/index.ts.md#interface-resolveFindings) | function | ×1 | ×1 | Marks the findings `ids` resolved, all or none; their verdicts stay and an earlier resolution is replaced. Those… | `packages/memory-store/ts/exploration/index.ts:394-416` |
| [`runExplorationCli`](exploration/cli.ts.md#interface-runExplorationCli) | function | ×1 | ×1 | Runs one invocation; `argv` starts with `exploration`, apart from options. | `packages/memory-store/ts/exploration/cli.ts:217-228` |
| [`startExploration`](exploration/index.ts.md#interface-startExploration) | function | ×1 | ×1 | Starts the exploration at the path `exploration` with `start`, an object of the texts `goal`, `yardstick` and… | `packages/memory-store/ts/exploration/index.ts:172-183` |

**`EXPLORATION_OPTIONS`** · `packages/memory-store/ts/exploration/cli.ts:44-57` · constant · ×1 files · ×1 uses

```ts
export const EXPLORATION_OPTIONS
```

**`Evidence`** · `packages/memory-store/ts/exploration/index.ts:32` · re-export · ×1 files · ×3 uses

Defined in [`packages/memory-store/ts/exploration/report-tool.ts`](exploration/report-tool.ts.md#interface-Evidence)

**`Evidence`** · `packages/memory-store/ts/exploration/report-tool.ts:18` · type · ×1 files · ×3 uses

```ts
export type Evidence
```

**`Explanation`** · `packages/memory-store/ts/exploration/index.ts:26` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](exploration/records.ts.md#interface-Explanation)

**`Explanation`** · `packages/memory-store/ts/exploration/records.ts:31` · type · ×1 files · ×2 uses

```ts
export type Explanation
```

A finding in plain words, for a person who does not know the code.

**`FindingOutcome`** · `packages/memory-store/ts/exploration/explainer.ts:34` · type · ×1 files · ×2 uses

```ts
export type FindingOutcome
```

An optional field that is null is the same as one left out.

**`FindingOutcome`** · `packages/memory-store/ts/exploration/index.ts:30` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/exploration/explainer.ts`](exploration/explainer.ts.md#interface-FindingOutcome)

**`FindingReport`** · `packages/memory-store/ts/exploration/index.ts:32` · re-export · ×1 files · ×5 uses

Defined in [`packages/memory-store/ts/exploration/report-tool.ts`](exploration/report-tool.ts.md#interface-FindingReport)

**`FindingReport`** · `packages/memory-store/ts/exploration/report-tool.ts:20` · type · ×1 files · ×5 uses

```ts
export type FindingReport
```

**`REPORTED_EXPLORATION`** · `packages/memory-store/ts/exploration/index.ts:35` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/exploration/reported.ts`](exploration/reported.ts.md#interface-REPORTED_EXPLORATION)

**`REPORTED_EXPLORATION`** · `packages/memory-store/ts/exploration/reported.ts:11` · constant · ×1 files · ×2 uses

```ts
export const REPORTED_EXPLORATION
```

The name of the exploration that holds a repository's reported findings.

**`ReportSource`** · `packages/memory-store/ts/exploration/index.ts:35` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/exploration/reported.ts`](exploration/reported.ts.md#interface-ReportSource)

**`ReportSource`** · `packages/memory-store/ts/exploration/reported.ts:14-23` · interface · ×1 files · ×2 uses

```ts
export interface ReportSource
```

Where a report comes from, set by the program that takes it, never by the agent.

**`addFindings`** · `packages/memory-store/ts/exploration/index.ts:230-250` · function · ×1 files · ×1 uses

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

**`applyExplainerReport`** · `packages/memory-store/ts/exploration/index.ts:367-381` · function · ×1 files · ×1 uses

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

**`recordExplainFailure`** · `packages/memory-store/ts/exploration/index.ts:384-388` · function · ×1 files · ×1 uses

```ts
export async function recordExplainFailure(run: ExplainerRun, reason: string, by: string, options: StoreOptions = {}): Promise<void>
```

Adds one failure to those of `run.ids` that are still open and unexplained; nothing for a clean-up.

**`reportFinding`** · `packages/memory-store/ts/exploration/index.ts:284-300` · function · ×1 files · ×2 uses

```ts
export async function reportFinding(
  repository: string,
  report: FindingReport,
  source: ReportSource,
  options: StoreOptions = {},
): Promise<ReportOutcome>
```

Stores what an agent noticed in `repository`, or counts it as one more sighting of the finding it repeats.

**`resolveFindings`** · `packages/memory-store/ts/exploration/index.ts:394-416` · function · ×1 files · ×1 uses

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

**`runExplorationCli`** · `packages/memory-store/ts/exploration/cli.ts:217-228` · function · ×1 files · ×1 uses

```ts
export async function runExplorationCli(argv: readonly string[], readStdin: () => Promise<string>): Promise<Output>
```

Runs one invocation; `argv` starts with `exploration`, apart from options.

**`startExploration`** · `packages/memory-store/ts/exploration/index.ts:172-183` · function · ×1 files · ×1 uses

```ts
export async function startExploration(exploration: string, start: unknown, options: StoreOptions = {}): Promise<void>
```

Starts the exploration at the path `exploration` with `start`, an object of the texts `goal`, `yardstick` and `repository`.
Throws `invalid` for a wrong `start` and `refused` when the exploration exists already.
