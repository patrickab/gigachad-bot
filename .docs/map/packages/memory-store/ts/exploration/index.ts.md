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

- [`packages/memory-store/ts/exploration/records.ts`](records.ts.md)
- [`packages/memory-store/ts/exploration/report.ts`](report.ts.md)
- [`packages/memory-store/ts/plugin-kit.ts`](../plugin-kit.ts.md)

## Imported by

- [`packages/memory-store/ts/exploration/cli.ts`](cli.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ExplorationRole`](#interface-ExplorationRole) | type | ×1 | ×1 | A finder adds and lists findings; a judge also settles them. | `packages/memory-store/ts/exploration/index.ts:33` |
| [`ExplorationStart`](#interface-ExplorationStart) | type | ×1 | ×1 |  | `packages/memory-store/ts/exploration/index.ts:34` |
| [`Resolution`](#interface-Resolution) | interface | ×1 | ×1 | What a caller says to resolve findings; the date of the marking is set here. | `packages/memory-store/ts/exploration/index.ts:51-56` |
| [`explorationTool`](#interface-explorationTool) | function | ×1 | ×1 | The tool `exploration` through which an agent of `role` works on a started exploration. | `packages/memory-store/ts/exploration/index.ts:187-190` |
| [`renderOverview`](#interface-renderOverview) | function | ×1 | ×1 | The short form of a started exploration as Markdown: open findings by priority, then what waits, was closed or settled;… | `packages/memory-store/ts/exploration/index.ts:328-331` |
| [`renderReport`](#interface-renderReport) | function | ×1 | ×1 | The report of a started exploration as Markdown: its open findings, with `all` the resolved ones too. | `packages/memory-store/ts/exploration/index.ts:322-325` |
| [`reopenFindings`](#interface-reopenFindings) | function | ×1 | ×1 | Takes the resolutions of the findings `ids` away, all or none; throws `refused` when one has none of its own. | `packages/memory-store/ts/exploration/index.ts:304-310` |
| [`resolveFindings`](#interface-resolveFindings) | function | ×1 | ×1 | Marks the findings `ids` resolved, all or none, their verdicts unchanged; a resolution one has already is replaced. | `packages/memory-store/ts/exploration/index.ts:284-301` |
| [`startExploration`](#interface-startExploration) | function | ×1 | ×1 | Starts the exploration at the memory_store path `exploration`; throws `refused` when it exists already. | `packages/memory-store/ts/exploration/index.ts:173-184` |
| [`COMPLEXITY_SCALE`](records.ts.md#interface-COMPLEXITY_SCALE) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:30` |
| [`Exploration`](records.ts.md#interface-Exploration) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:30` |
| [`FINDING_KINDS`](records.ts.md#interface-FINDING_KINDS) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:30` |
| [`Finding`](records.ts.md#interface-Finding) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:30` |
| [`FindingProposal`](#interface-FindingProposal) | type | ×0 | ×0 | What a finder says about a finding; its verdict comes from a judge. | `packages/memory-store/ts/exploration/index.ts:36-39` |
| [`FindingVerdict`](#interface-FindingVerdict) | interface | ×0 | ×0 |  | `packages/memory-store/ts/exploration/index.ts:40-49` |
| [`GAIN_SCALE`](records.ts.md#interface-GAIN_SCALE) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:30` |
| [`LEVELS`](records.ts.md#interface-LEVELS) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:30` |
| [`RANKS`](records.ts.md#interface-RANKS) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:30` |
| [`RESOLUTIONS`](records.ts.md#interface-RESOLUTIONS) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:30` |
| [`RefusedVerdict`](#interface-RefusedVerdict) | interface | ×0 | ×0 |  | `packages/memory-store/ts/exploration/index.ts:57-60` |
| [`STATUSES`](records.ts.md#interface-STATUSES) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:30` |
| [`addFindings`](#interface-addFindings) | function | ×0 | ×0 | Adds `proposals` in one append, all or nothing, and answers those added. One whose title, kind, file and line a held… | `packages/memory-store/ts/exploration/index.ts:216-236` |
| [`findingProposal`](#interface-findingProposal) | function | ×0 | ×0 | `data` as a proposal, a missing `boundary` as []; throws `invalid` naming the field that breaks a rule of the record. | `packages/memory-store/ts/exploration/index.ts:193-203` |
| [`isJudgementDue`](records.ts.md#interface-isJudgementDue) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:30` |
| [`isResolved`](records.ts.md#interface-isResolved) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:30` |
| [`listExplorations`](#interface-listExplorations) | function | ×0 | ×0 | The paths of the explorations kept for `repository`, a memory_store's name, the last changed first; with `sessions`… | `packages/memory-store/ts/exploration/index.ts:144-170` |
| [`readFindings`](#interface-readFindings) | function | ×0 | ×0 | Every finding of a started exploration, in the order added. | `packages/memory-store/ts/exploration/index.ts:206-209` |
| [`settleFindings`](#interface-settleFindings) | function | ×0 | ×0 | Applies each verdict on its own, in order, and answers the refused ones. One on a finding whose judgement is not due,… | `packages/memory-store/ts/exploration/index.ts:248-266` |

<a id="interface-ExplorationRole"></a>

**`ExplorationRole`** · `packages/memory-store/ts/exploration/index.ts:33` · type · ×1 files · ×1 uses

```ts
export type ExplorationRole
```

A finder adds and lists findings; a judge also settles them.

<a id="interface-ExplorationStart"></a>

**`ExplorationStart`** · `packages/memory-store/ts/exploration/index.ts:34` · type · ×1 files · ×1 uses

```ts
export type ExplorationStart
```

<a id="interface-Resolution"></a>

**`Resolution`** · `packages/memory-store/ts/exploration/index.ts:51-56` · interface · ×1 files · ×1 uses

```ts
export interface Resolution
```

What a caller says to resolve findings; the date of the marking is set here.

<a id="interface-explorationTool"></a>

**`explorationTool`** · `packages/memory-store/ts/exploration/index.ts:187-190` · function · ×1 files · ×1 uses

```ts
export async function explorationTool(exploration: string, role: ExplorationRole, options: StoreOptions = {}): Promise<RecordTool>
```

The tool `exploration` through which an agent of `role` works on a started exploration.

<a id="interface-renderOverview"></a>

**`renderOverview`** · `packages/memory-store/ts/exploration/index.ts:328-331` · function · ×1 files · ×1 uses

```ts
export async function renderOverview(exploration: string, { sessions, ...options }: StoreOptions & SessionScope = {}): Promise<string>
```

The short form of a started exploration as Markdown: open findings by priority, then what waits, was closed or settled; with `sessions` only theirs.

<a id="interface-renderReport"></a>

**`renderReport`** · `packages/memory-store/ts/exploration/index.ts:322-325` · function · ×1 files · ×1 uses

```ts
export async function renderReport(exploration: string, options: StoreOptions & { all?: boolean } = {}): Promise<string>
```

The report of a started exploration as Markdown: its open findings, with `all` the resolved ones too.

<a id="interface-reopenFindings"></a>

**`reopenFindings`** · `packages/memory-store/ts/exploration/index.ts:304-310` · function · ×1 files · ×1 uses

```ts
export async function reopenFindings(exploration: string, ids: readonly string[], by: string, options: StoreOptions = {}): Promise<void>
```

Takes the resolutions of the findings `ids` away, all or none; throws `refused` when one has none of its own.

<a id="interface-resolveFindings"></a>

**`resolveFindings`** · `packages/memory-store/ts/exploration/index.ts:284-301` · function · ×1 files · ×1 uses

```ts
export async function resolveFindings(
  exploration: string,
  ids: readonly string[],
  resolution: Resolution,
  by: string,
  options: StoreOptions = {},
): Promise<void>
```

Marks the findings `ids` resolved, all or none, their verdicts unchanged; a resolution one has already is replaced.

<a id="interface-startExploration"></a>

**`startExploration`** · `packages/memory-store/ts/exploration/index.ts:173-184` · function · ×1 files · ×1 uses

```ts
export async function startExploration(exploration: string, start: ExplorationStart, options: StoreOptions = {}): Promise<void>
```

Starts the exploration at the memory_store path `exploration`; throws `refused` when it exists already.

<a id="interface-COMPLEXITY_SCALE"></a>

**`COMPLEXITY_SCALE`** · `packages/memory-store/ts/exploration/index.ts:30` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-COMPLEXITY_SCALE)

<a id="interface-Exploration"></a>

**`Exploration`** · `packages/memory-store/ts/exploration/index.ts:30` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-Exploration)

<a id="interface-FINDING_KINDS"></a>

**`FINDING_KINDS`** · `packages/memory-store/ts/exploration/index.ts:30` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-FINDING_KINDS)

<a id="interface-Finding"></a>

**`Finding`** · `packages/memory-store/ts/exploration/index.ts:30` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-Finding)

<a id="interface-FindingProposal"></a>

**`FindingProposal`** · `packages/memory-store/ts/exploration/index.ts:36-39` · type · ×0 files · ×0 uses

```ts
export type FindingProposal
```

What a finder says about a finding; its verdict comes from a judge.

<a id="interface-FindingVerdict"></a>

**`FindingVerdict`** · `packages/memory-store/ts/exploration/index.ts:40-49` · interface · ×0 files · ×0 uses

```ts
export interface FindingVerdict
```

<a id="interface-GAIN_SCALE"></a>

**`GAIN_SCALE`** · `packages/memory-store/ts/exploration/index.ts:30` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-GAIN_SCALE)

<a id="interface-LEVELS"></a>

**`LEVELS`** · `packages/memory-store/ts/exploration/index.ts:30` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-LEVELS)

<a id="interface-RANKS"></a>

**`RANKS`** · `packages/memory-store/ts/exploration/index.ts:30` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-RANKS)

<a id="interface-RESOLUTIONS"></a>

**`RESOLUTIONS`** · `packages/memory-store/ts/exploration/index.ts:30` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-RESOLUTIONS)

<a id="interface-RefusedVerdict"></a>

**`RefusedVerdict`** · `packages/memory-store/ts/exploration/index.ts:57-60` · interface · ×0 files · ×0 uses

```ts
export interface RefusedVerdict
```

<a id="interface-STATUSES"></a>

**`STATUSES`** · `packages/memory-store/ts/exploration/index.ts:30` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-STATUSES)

<a id="interface-addFindings"></a>

**`addFindings`** · `packages/memory-store/ts/exploration/index.ts:216-236` · function · ×0 files · ×0 uses

```ts
export async function addFindings(
  exploration: string,
  proposals: readonly FindingProposal[],
  by: string,
  options: StoreOptions = {},
): Promise<Finding[]>
```

Adds `proposals` in one append, all or nothing, and answers those added.
One whose title, kind, file and line a held finding has already is skipped, so a report can be loaded twice;
a held one resolved as fixed or obsolete does not count.

<a id="interface-findingProposal"></a>

**`findingProposal`** · `packages/memory-store/ts/exploration/index.ts:193-203` · function · ×0 files · ×0 uses

```ts
export function findingProposal(data: unknown): FindingProposal
```

`data` as a proposal, a missing `boundary` as []; throws `invalid` naming the field that breaks a rule of the record.

<a id="interface-isJudgementDue"></a>

**`isJudgementDue`** · `packages/memory-store/ts/exploration/index.ts:30` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-isJudgementDue)

<a id="interface-isResolved"></a>

**`isResolved`** · `packages/memory-store/ts/exploration/index.ts:30` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-isResolved)

<a id="interface-listExplorations"></a>

**`listExplorations`** · `packages/memory-store/ts/exploration/index.ts:144-170` · function · ×0 files · ×0 uses

```ts
export async function listExplorations(repository: string, { sessions, ...options }: StoreOptions & SessionScope = {}): Promise<string[]>
```

The paths of the explorations kept for `repository`, a memory_store's name, the last changed first; with `sessions` only those holding a finding of one, an unreadable one left out.

<a id="interface-readFindings"></a>

**`readFindings`** · `packages/memory-store/ts/exploration/index.ts:206-209` · function · ×0 files · ×0 uses

```ts
export async function readFindings(exploration: string, options: StoreOptions = {}): Promise<Finding[]>
```

Every finding of a started exploration, in the order added.

<a id="interface-settleFindings"></a>

**`settleFindings`** · `packages/memory-store/ts/exploration/index.ts:248-266` · function · ×0 files · ×0 uses

```ts
export async function settleFindings(
  exploration: string,
  verdicts: readonly FindingVerdict[],
  by: string,
  options: StoreOptions = {},
): Promise<RefusedVerdict[]>
```

Applies each verdict on its own, in order, and answers the refused ones.
One on a finding whose judgement is not due, or that repeats its link to a rejected original, changes nothing and is
no refusal, so a report can be loaded twice.
