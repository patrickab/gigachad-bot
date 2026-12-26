# `packages`

Self-contained packages the app builds on: agent factory and control, model calls, merging, stored knowledge and more.

Each package solves one problem behind an interface of its own, so that more than one program can use it: the app runs its agents through harness-bridge, for example, and so does the agent factory when its settings turn that on.

genai-host, the app's local service for models and agents, takes model calls from completion-bridge, agent threads from harness-bridge and the user's long-term memory from memory-store. agent-catalogues is where the sources of installable agents, skills and connectors are offered for genai-host to install into harness-bridge's library. The agent factory, which has agents code changes in the background, stands beside the app: it is installed as a command from promoted releases, so a change to its code takes effect there only after a promotion. merge-queue holds how work lands on a branch of a git repository, such as moving the branch under a lock. machine-settings answers what differs per machine, such as its core count, to TypeScript code as an import and to shell scripts as a command.

## Where to change

- Support another coding agent program: `packages/harness-bridge`
- Send chat completions through another engine: `packages/completion-bridge`
- Change the repository map or what agents remember about the user: `packages/memory-store`
- Add a value that differs per machine, or change its default: `packages/machine-settings`
- Offer another source of agents, skills or connectors: `packages/agent-catalogues`

## Parent

- [`.`](../module-map.md)

## Contents

| Name                                                  | Description |
| ----------------------------------------------------- | --- |
| [`agent-catalogues/`](packages/agent-catalogues.md)   | ? |
| [`agent-factory/`](packages/agent-factory.md)         | The agent factory: runs coding agents in the background, checks their work and merges it into a repository. |
| [`completion-bridge/`](packages/completion-bridge.md) | Package that runs the app's chat completions through Pi or OMP, and its model list and provider quota through Pi. |
| [`harness-bridge/`](packages/harness-bridge.md)       | Package through which apps configure, run and follow coding agents without depending on one agent program. |
| [`machine-settings/`](packages/machine-settings.md)   | Package that answers what differs per machine, such as its name and core limits, from one optional settings file. |
| [`memory-store/`](packages/memory-store.md)           | Package for what agents remember: file-based memory, repository map, memory about the user, exploration findings. |
| [`merge-queue/`](packages/merge-queue.md)             | ? |

## Imports from

- [`scripts/`](scripts.md)

## Imported by

- [`factory/`](factory.md)
- [`src/frontend/lib/domain/`](src/frontend/lib/domain.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Evidence`](packages/memory-store/ts/exploration/report-tool.ts.md#interface-Evidence) | re-export | ×1 | ×3 | from packages/memory-store/ts/exploration/report-tool.ts | `packages/memory-store/ts/exploration/index.ts:52` |
| [`Evidence`](packages/memory-store/ts/exploration/report-tool.ts.md#interface-Evidence) | type | ×1 | ×3 |  | `packages/memory-store/ts/exploration/report-tool.ts:20` |
| [`Explanation`](packages/memory-store/ts/exploration/records.ts.md#interface-Explanation) | re-export | ×1 | ×2 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:46` |
| [`Explanation`](packages/memory-store/ts/exploration/records.ts.md#interface-Explanation) | interface | ×1 | ×2 | A finding in plain words, for a person who does not know the code. | `packages/memory-store/ts/exploration/records.ts:63-73` |
| [`FindingOutcome`](packages/memory-store/ts/exploration/explainer.ts.md#interface-FindingOutcome) | type | ×1 | ×2 |  | `packages/memory-store/ts/exploration/explainer.ts:52` |
| [`FindingOutcome`](packages/memory-store/ts/exploration/explainer.ts.md#interface-FindingOutcome) | re-export | ×1 | ×2 | from packages/memory-store/ts/exploration/explainer.ts | `packages/memory-store/ts/exploration/index.ts:50` |
| [`FindingReport`](packages/memory-store/ts/exploration/report-tool.ts.md#interface-FindingReport) | re-export | ×1 | ×5 | from packages/memory-store/ts/exploration/report-tool.ts | `packages/memory-store/ts/exploration/index.ts:52` |
| [`FindingReport`](packages/memory-store/ts/exploration/report-tool.ts.md#interface-FindingReport) | interface | ×1 | ×5 |  | `packages/memory-store/ts/exploration/report-tool.ts:22-28` |
| [`REPORTED_EXPLORATION`](packages/memory-store/ts/exploration/reported.ts.md#interface-REPORTED_EXPLORATION) | re-export | ×1 | ×2 | from packages/memory-store/ts/exploration/reported.ts | `packages/memory-store/ts/exploration/index.ts:54` |
| [`REPORTED_EXPLORATION`](packages/memory-store/ts/exploration/reported.ts.md#interface-REPORTED_EXPLORATION) | constant | ×1 | ×2 | The name of the exploration that holds a repository's reported findings. | `packages/memory-store/ts/exploration/reported.ts:17` |
| [`ReportSource`](packages/memory-store/ts/exploration/reported.ts.md#interface-ReportSource) | re-export | ×1 | ×2 | from packages/memory-store/ts/exploration/reported.ts | `packages/memory-store/ts/exploration/index.ts:54` |
| [`ReportSource`](packages/memory-store/ts/exploration/reported.ts.md#interface-ReportSource) | interface | ×1 | ×2 | Where a report comes from; set by the tool, never by the agent. | `packages/memory-store/ts/exploration/reported.ts:20-29` |
| [`addFindings`](packages/memory-store/ts/exploration/index.ts.md#interface-addFindings) | function | ×1 | ×1 | Adds `proposals` in one append, all or nothing, and answers those added. One whose title, category and places of… | `packages/memory-store/ts/exploration/index.ts:236-256` |
| [`applyExplainerReport`](packages/memory-store/ts/exploration/index.ts.md#interface-applyExplainerReport) | function | ×1 | ×1 | Applies every usable outcome of `report` in one append; a report applied twice changes nothing the second time. `by`… | `packages/memory-store/ts/exploration/index.ts:377-391` |
| [`recordExplainFailure`](packages/memory-store/ts/exploration/index.ts.md#interface-recordExplainFailure) | function | ×1 | ×1 | Adds one failure to those of `run.ids` that are still open and unexplained; nothing for a clean-up. | `packages/memory-store/ts/exploration/index.ts:394-398` |
| [`reportFinding`](packages/memory-store/ts/exploration/index.ts.md#interface-reportFinding) | function | ×1 | ×2 | Stores what an agent noticed in `repository`, or counts it as one more sighting of the finding it repeats. | `packages/memory-store/ts/exploration/index.ts:290-306` |
| [`resolveFindings`](packages/memory-store/ts/exploration/index.ts.md#interface-resolveFindings) | function | ×1 | ×1 | Marks the findings `ids` resolved, all or none, their verdicts unchanged; a resolution one has already is replaced.… | `packages/memory-store/ts/exploration/index.ts:404-426` |
| [`startExploration`](packages/memory-store/ts/exploration/index.ts.md#interface-startExploration) | function | ×1 | ×1 | Starts the exploration at the memory_store path `exploration`; throws `refused` when it exists already. | `packages/memory-store/ts/exploration/index.ts:193-204` |

**`Evidence`** · `packages/memory-store/ts/exploration/index.ts:52` · re-export · ×1 files · ×3 uses

Defined in [`packages/memory-store/ts/exploration/report-tool.ts`](packages/memory-store/ts/exploration/report-tool.ts.md#interface-Evidence)

**`Evidence`** · `packages/memory-store/ts/exploration/report-tool.ts:20` · type · ×1 files · ×3 uses

```ts
export type Evidence
```

**`Explanation`** · `packages/memory-store/ts/exploration/index.ts:46` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](packages/memory-store/ts/exploration/records.ts.md#interface-Explanation)

**`Explanation`** · `packages/memory-store/ts/exploration/records.ts:63-73` · interface · ×1 files · ×2 uses

```ts
export interface Explanation
```

A finding in plain words, for a person who does not know the code.

**`FindingOutcome`** · `packages/memory-store/ts/exploration/explainer.ts:52` · type · ×1 files · ×2 uses

```ts
export type FindingOutcome
```

**`FindingOutcome`** · `packages/memory-store/ts/exploration/index.ts:50` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/exploration/explainer.ts`](packages/memory-store/ts/exploration/explainer.ts.md#interface-FindingOutcome)

**`FindingReport`** · `packages/memory-store/ts/exploration/index.ts:52` · re-export · ×1 files · ×5 uses

Defined in [`packages/memory-store/ts/exploration/report-tool.ts`](packages/memory-store/ts/exploration/report-tool.ts.md#interface-FindingReport)

**`FindingReport`** · `packages/memory-store/ts/exploration/report-tool.ts:22-28` · interface · ×1 files · ×5 uses

```ts
export interface FindingReport
```

**`REPORTED_EXPLORATION`** · `packages/memory-store/ts/exploration/index.ts:54` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/exploration/reported.ts`](packages/memory-store/ts/exploration/reported.ts.md#interface-REPORTED_EXPLORATION)

**`REPORTED_EXPLORATION`** · `packages/memory-store/ts/exploration/reported.ts:17` · constant · ×1 files · ×2 uses

```ts
export const REPORTED_EXPLORATION
```

The name of the exploration that holds a repository's reported findings.

**`ReportSource`** · `packages/memory-store/ts/exploration/index.ts:54` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/exploration/reported.ts`](packages/memory-store/ts/exploration/reported.ts.md#interface-ReportSource)

**`ReportSource`** · `packages/memory-store/ts/exploration/reported.ts:20-29` · interface · ×1 files · ×2 uses

```ts
export interface ReportSource
```

Where a report comes from; set by the tool, never by the agent.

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

**`applyExplainerReport`** · `packages/memory-store/ts/exploration/index.ts:377-391` · function · ×1 files · ×1 uses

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

**`recordExplainFailure`** · `packages/memory-store/ts/exploration/index.ts:394-398` · function · ×1 files · ×1 uses

```ts
export async function recordExplainFailure(run: ExplainerRun, reason: string, by: string, options: StoreOptions = {}): Promise<void>
```

Adds one failure to those of `run.ids` that are still open and unexplained; nothing for a clean-up.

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

**`resolveFindings`** · `packages/memory-store/ts/exploration/index.ts:404-426` · function · ×1 files · ×1 uses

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

**`startExploration`** · `packages/memory-store/ts/exploration/index.ts:193-204` · function · ×1 files · ×1 uses

```ts
export async function startExploration(exploration: string, start: ExplorationStart, options: StoreOptions = {}): Promise<void>
```

Starts the exploration at the memory_store path `exploration`; throws `refused` when it exists already.
