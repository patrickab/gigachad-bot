# `packages/memory-store/ts/exploration/index.ts`

Library through which many agents record, judge and resolve problems found in one repository, and get a report of them.
Entry: Library `memory-store/exploration`

An exploration is one such search, with a goal and a yardstick for what counts. Agents write single findings through a tool cut to their role, finder or judge; programs that hold whole agent reports load them in bulk, and a caller marks findings resolved or opens them again. The library stores and renders, and starts no agent itself.

Consumes:
- The memory-store core for logs, role schemas and path checks, reached through the plugin kit
- The record rules, which are run before a proposal is stored and before an exploration is created

Provides:
- A tool per role: a finder adds and lists findings, a judge can also edit status, reason, rank and duplicate link; its list leaves out resolved findings unless `data.all` is true and ends with open and resolved counts per kind
- Bulk loading that bears the same report twice: repeated proposals are skipped, verdicts on settled findings change nothing
- A proposal that repeats a finding resolved as fixed or obsolete, itself or through its original, is added again as a new one; one repeating an open, rejected or dropped finding is skipped
- Bulk adding is one append, all or nothing; bulk settling applies each verdict on its own and answers the refused ones
- Marking a finding resolved (replacing an earlier resolution) and reopening one that has a resolution of its own
- A `not_found` error for an exploration that was not started

Invariants:
- Neither a proposal nor a verdict sets a resolution field
- A resolved finding is never due for judgement
- In bulk adding, two proposals with the same title, kind, file and line count as one finding; a role's tool adds both
- A start is validated before its store is created, so a start with invalid fields leaves none behind
- A new finding field belongs to the proposal unless it is listed among the non-proposal fields

State:
- Per exploration a memory_store folder with `exploration.jsonl` (one item) and `findings.jsonl`

Facts:
- A finding stored without `boundary` or resolution fields reads as having an empty boundary and being open
- The date of a resolution is set here, in UTC
- When bulk settling meets an error other than `invalid` or `not_found`, it throws, and the verdicts before it stay applied
- Starting an exploration that already exists is refused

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
| [`ExplorationRole`](#interface-ExplorationRole) | type | ×1 | ×1 | A finder adds and lists findings; a judge also settles them. | `packages/memory-store/ts/exploration/index.ts:32` |
| [`ExplorationStart`](#interface-ExplorationStart) | type | ×1 | ×1 |  | `packages/memory-store/ts/exploration/index.ts:33` |
| [`Resolution`](#interface-Resolution) | interface | ×1 | ×1 | What a caller says to resolve a finding; the date of the marking is set here. | `packages/memory-store/ts/exploration/index.ts:47-52` |
| [`explorationTool`](#interface-explorationTool) | function | ×1 | ×1 | The tool `exploration` through which an agent of `role` works on a started exploration. | `packages/memory-store/ts/exploration/index.ts:141-144` |
| [`renderReport`](#interface-renderReport) | function | ×1 | ×1 | The report of a started exploration as Markdown: its open findings, with `all` the resolved ones too. | `packages/memory-store/ts/exploration/index.ts:281-284` |
| [`reopenFinding`](#interface-reopenFinding) | function | ×1 | ×1 | Takes the resolution of the finding `id` away; throws `refused` when it has none of its own. | `packages/memory-store/ts/exploration/index.ts:266-278` |
| [`resolveFinding`](#interface-resolveFinding) | function | ×1 | ×1 | Marks the finding `id` resolved, its verdict unchanged; a resolution it has already is replaced. | `packages/memory-store/ts/exploration/index.ts:246-263` |
| [`startExploration`](#interface-startExploration) | function | ×1 | ×1 | Starts the exploration at the memory_store path `exploration`; throws `refused` when it exists already. | `packages/memory-store/ts/exploration/index.ts:127-138` |
| [`Exploration`](records.ts.md#interface-Exploration) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:29` |
| [`FINDING_KINDS`](records.ts.md#interface-FINDING_KINDS) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:29` |
| [`Finding`](records.ts.md#interface-Finding) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:29` |
| [`FindingProposal`](#interface-FindingProposal) | type | ×0 | ×0 | What a finder says about a finding; its verdict comes from a judge. | `packages/memory-store/ts/exploration/index.ts:35-38` |
| [`FindingVerdict`](#interface-FindingVerdict) | interface | ×0 | ×0 |  | `packages/memory-store/ts/exploration/index.ts:39-45` |
| [`RANKS`](records.ts.md#interface-RANKS) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:29` |
| [`RESOLUTIONS`](records.ts.md#interface-RESOLUTIONS) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:29` |
| [`RefusedVerdict`](#interface-RefusedVerdict) | interface | ×0 | ×0 |  | `packages/memory-store/ts/exploration/index.ts:53-56` |
| [`STATUSES`](records.ts.md#interface-STATUSES) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:29` |
| [`addFindings`](#interface-addFindings) | function | ×0 | ×0 | Adds `proposals` in one append, all or nothing, and answers those added. One whose title, kind, file and line a held… | `packages/memory-store/ts/exploration/index.ts:170-190` |
| [`findingProposal`](#interface-findingProposal) | function | ×0 | ×0 | `data` as a proposal, a missing `boundary` as []; throws `invalid` naming the field that breaks a rule of the record. | `packages/memory-store/ts/exploration/index.ts:147-157` |
| [`isJudgementDue`](#interface-isJudgementDue) | function | ×0 | ×0 | Whether `finding` needs a verdict: it is open, and proposed or a duplicate whose original among `findings` is rejected. | `packages/memory-store/ts/exploration/index.ts:198-203` |
| [`isResolved`](records.ts.md#interface-isResolved) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:29` |
| [`readFindings`](#interface-readFindings) | function | ×0 | ×0 | Every finding of a started exploration, in the order added. | `packages/memory-store/ts/exploration/index.ts:160-163` |
| [`settleFindings`](#interface-settleFindings) | function | ×0 | ×0 | Applies each verdict on its own, in order, and answers the refused ones. One on a finding whose judgement is not due,… | `packages/memory-store/ts/exploration/index.ts:210-228` |

<a id="interface-ExplorationRole"></a>

**`ExplorationRole`** · `packages/memory-store/ts/exploration/index.ts:32` · type · ×1 files · ×1 uses

```ts
export type ExplorationRole
```

A finder adds and lists findings; a judge also settles them.

<a id="interface-ExplorationStart"></a>

**`ExplorationStart`** · `packages/memory-store/ts/exploration/index.ts:33` · type · ×1 files · ×1 uses

```ts
export type ExplorationStart
```

<a id="interface-Resolution"></a>

**`Resolution`** · `packages/memory-store/ts/exploration/index.ts:47-52` · interface · ×1 files · ×1 uses

```ts
export interface Resolution
```

What a caller says to resolve a finding; the date of the marking is set here.

<a id="interface-explorationTool"></a>

**`explorationTool`** · `packages/memory-store/ts/exploration/index.ts:141-144` · function · ×1 files · ×1 uses

```ts
export async function explorationTool(exploration: string, role: ExplorationRole, options: StoreOptions = {}): Promise<RecordTool>
```

The tool `exploration` through which an agent of `role` works on a started exploration.

<a id="interface-renderReport"></a>

**`renderReport`** · `packages/memory-store/ts/exploration/index.ts:281-284` · function · ×1 files · ×1 uses

```ts
export async function renderReport(exploration: string, options: StoreOptions & { all?: boolean } = {}): Promise<string>
```

The report of a started exploration as Markdown: its open findings, with `all` the resolved ones too.

<a id="interface-reopenFinding"></a>

**`reopenFinding`** · `packages/memory-store/ts/exploration/index.ts:266-278` · function · ×1 files · ×1 uses

```ts
export async function reopenFinding(exploration: string, id: string, by: string, options: StoreOptions = {}): Promise<void>
```

Takes the resolution of the finding `id` away; throws `refused` when it has none of its own.

<a id="interface-resolveFinding"></a>

**`resolveFinding`** · `packages/memory-store/ts/exploration/index.ts:246-263` · function · ×1 files · ×1 uses

```ts
export async function resolveFinding(
  exploration: string,
  id: string,
  resolution: Resolution,
  by: string,
  options: StoreOptions = {},
): Promise<void>
```

Marks the finding `id` resolved, its verdict unchanged; a resolution it has already is replaced.

<a id="interface-startExploration"></a>

**`startExploration`** · `packages/memory-store/ts/exploration/index.ts:127-138` · function · ×1 files · ×1 uses

```ts
export async function startExploration(exploration: string, start: ExplorationStart, options: StoreOptions = {}): Promise<void>
```

Starts the exploration at the memory_store path `exploration`; throws `refused` when it exists already.

<a id="interface-Exploration"></a>

**`Exploration`** · `packages/memory-store/ts/exploration/index.ts:29` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-Exploration)

<a id="interface-FINDING_KINDS"></a>

**`FINDING_KINDS`** · `packages/memory-store/ts/exploration/index.ts:29` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-FINDING_KINDS)

<a id="interface-Finding"></a>

**`Finding`** · `packages/memory-store/ts/exploration/index.ts:29` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-Finding)

<a id="interface-FindingProposal"></a>

**`FindingProposal`** · `packages/memory-store/ts/exploration/index.ts:35-38` · type · ×0 files · ×0 uses

```ts
export type FindingProposal
```

What a finder says about a finding; its verdict comes from a judge.

<a id="interface-FindingVerdict"></a>

**`FindingVerdict`** · `packages/memory-store/ts/exploration/index.ts:39-45` · interface · ×0 files · ×0 uses

```ts
export interface FindingVerdict
```

<a id="interface-RANKS"></a>

**`RANKS`** · `packages/memory-store/ts/exploration/index.ts:29` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-RANKS)

<a id="interface-RESOLUTIONS"></a>

**`RESOLUTIONS`** · `packages/memory-store/ts/exploration/index.ts:29` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-RESOLUTIONS)

<a id="interface-RefusedVerdict"></a>

**`RefusedVerdict`** · `packages/memory-store/ts/exploration/index.ts:53-56` · interface · ×0 files · ×0 uses

```ts
export interface RefusedVerdict
```

<a id="interface-STATUSES"></a>

**`STATUSES`** · `packages/memory-store/ts/exploration/index.ts:29` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-STATUSES)

<a id="interface-addFindings"></a>

**`addFindings`** · `packages/memory-store/ts/exploration/index.ts:170-190` · function · ×0 files · ×0 uses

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

**`findingProposal`** · `packages/memory-store/ts/exploration/index.ts:147-157` · function · ×0 files · ×0 uses

```ts
export function findingProposal(data: unknown): FindingProposal
```

`data` as a proposal, a missing `boundary` as []; throws `invalid` naming the field that breaks a rule of the record.

<a id="interface-isJudgementDue"></a>

**`isJudgementDue`** · `packages/memory-store/ts/exploration/index.ts:198-203` · function · ×0 files · ×0 uses

```ts
export function isJudgementDue(finding: Finding, findings: readonly Finding[]): boolean
```

Whether `finding` needs a verdict: it is open, and proposed or a duplicate whose original among `findings` is rejected.

<a id="interface-isResolved"></a>

**`isResolved`** · `packages/memory-store/ts/exploration/index.ts:29` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-isResolved)

<a id="interface-readFindings"></a>

**`readFindings`** · `packages/memory-store/ts/exploration/index.ts:160-163` · function · ×0 files · ×0 uses

```ts
export async function readFindings(exploration: string, options: StoreOptions = {}): Promise<Finding[]>
```

Every finding of a started exploration, in the order added.

<a id="interface-settleFindings"></a>

**`settleFindings`** · `packages/memory-store/ts/exploration/index.ts:210-228` · function · ×0 files · ×0 uses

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
