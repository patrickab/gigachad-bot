# `packages/memory-store`

Package for what agents remember: file-based memory, repository map, memory about the user, exploration findings.

Agents and programs keep lasting knowledge here as plain files that they share without a server. Four things build on this file store: the repository map, which describes what each file and directory of a repository is for; the user memory, which holds lasting facts about the user; the changelog, which records what each landing the agent factory makes on a repository's default branch changed; and the exploration, which collects the problems agents find in a repository and what became of them, and renders a report. The library also offers the queue for a limited number of slots on which the factory's work folders and the package `merge-queue` are built.

Agents work through the commands `memory-store` and `repo-map` or through tools a program offers them, programs through the library in `ts/`. All of them change the same files, so the library itself keeps concurrent writes apart with file locks and takes over a lock that a crashed process left. `repo-map` can also serve the repository map as a web page. The Linux desktop app in `apps/` puts a native window around that page, asks for the server's address and guards which pages the window may show.

## Boundaries

- Other packages can import only its six library entries: the store, the user memory, the changelog, the exploration, the repository map and the slot queue
- The commands and the library run under Bun straight from their TypeScript sources, without a build step: the map viewer bundles its browser code in memory when it runs, and only the desktop app is built beforehand

## Where to change

- Change how memory files are stored, locked or checked: `packages/memory-store/ts/lock.ts`, `packages/memory-store/ts/store`
- Change the repository map, its command or its web viewer: `packages/memory-store/ts/repo_map`
- Change what agents remember about the user and how they edit it: `packages/memory-store/ts/user_memory`
- Change how agents record and explain findings about a repository: `packages/memory-store/ts/exploration`
- Offer another command or library entry to other packages: `packages/memory-store/README.md`, `packages/memory-store/package.json`

## Parent

- [`packages/`](../packages.md)

## Contents

| Name                                             | Description |
| ------------------------------------------------ | --- |
| [`apps/`](memory-store/apps.md)                  | Holds the desktop application of the memory-store package: a Linux window for browsing repository maps. |
| [`ts/`](memory-store/ts.md)                      | Stores agents' memory as plain files; repository map, user memory, changelog and exploration findings build on it. |
| [`.gitignore`](memory-store/.gitignore.md)       | Keeps run output and installed dependencies of the memory-store package out of git. |
| [`README.md`](memory-store/README.md.md)         | Guide to memory-store, the file-based memory for agents: terms, command line, library and the plugins built on it. |
| [`bunfig.toml`](memory-store/bunfig.toml.md)     | A temp folder of the run's own, removed with it. |
| [`package.json`](memory-store/package.json.md)   | Package manifest of memory-store: its two commands, seven library entries, scripts and dependencies. |
| [`tsconfig.json`](memory-store/tsconfig.json.md) | Type-check settings for memory-store and the web page of its explorer app. |

## Imported by

- [`factory/`](../factory.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`Evidence`](memory-store/ts/exploration/report-tool.ts.md#interface-Evidence) | re-export | ×1 | ×3 | from packages/memory-store/ts/exploration/report-tool.ts | `packages/memory-store/ts/exploration/index.ts:52` |
| [`Evidence`](memory-store/ts/exploration/report-tool.ts.md#interface-Evidence) | type | ×1 | ×3 |  | `packages/memory-store/ts/exploration/report-tool.ts:20` |
| [`Explanation`](memory-store/ts/exploration/records.ts.md#interface-Explanation) | re-export | ×1 | ×2 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:46` |
| [`Explanation`](memory-store/ts/exploration/records.ts.md#interface-Explanation) | interface | ×1 | ×2 | A finding in plain words, for a person who does not know the code. | `packages/memory-store/ts/exploration/records.ts:63-73` |
| [`FindingOutcome`](memory-store/ts/exploration/explainer.ts.md#interface-FindingOutcome) | type | ×1 | ×2 |  | `packages/memory-store/ts/exploration/explainer.ts:52` |
| [`FindingOutcome`](memory-store/ts/exploration/explainer.ts.md#interface-FindingOutcome) | re-export | ×1 | ×2 | from packages/memory-store/ts/exploration/explainer.ts | `packages/memory-store/ts/exploration/index.ts:50` |
| [`FindingReport`](memory-store/ts/exploration/report-tool.ts.md#interface-FindingReport) | re-export | ×1 | ×5 | from packages/memory-store/ts/exploration/report-tool.ts | `packages/memory-store/ts/exploration/index.ts:52` |
| [`FindingReport`](memory-store/ts/exploration/report-tool.ts.md#interface-FindingReport) | interface | ×1 | ×5 |  | `packages/memory-store/ts/exploration/report-tool.ts:22-28` |
| [`REPORTED_EXPLORATION`](memory-store/ts/exploration/reported.ts.md#interface-REPORTED_EXPLORATION) | re-export | ×1 | ×2 | from packages/memory-store/ts/exploration/reported.ts | `packages/memory-store/ts/exploration/index.ts:54` |
| [`REPORTED_EXPLORATION`](memory-store/ts/exploration/reported.ts.md#interface-REPORTED_EXPLORATION) | constant | ×1 | ×2 | The name of the exploration that holds a repository's reported findings. | `packages/memory-store/ts/exploration/reported.ts:17` |
| [`ReportSource`](memory-store/ts/exploration/reported.ts.md#interface-ReportSource) | re-export | ×1 | ×2 | from packages/memory-store/ts/exploration/reported.ts | `packages/memory-store/ts/exploration/index.ts:54` |
| [`ReportSource`](memory-store/ts/exploration/reported.ts.md#interface-ReportSource) | interface | ×1 | ×2 | Where a report comes from; set by the tool, never by the agent. | `packages/memory-store/ts/exploration/reported.ts:20-29` |
| [`addFindings`](memory-store/ts/exploration/index.ts.md#interface-addFindings) | function | ×1 | ×1 | Adds `proposals` in one append, all or nothing, and answers those added. One whose title, category and places of… | `packages/memory-store/ts/exploration/index.ts:236-256` |
| [`applyExplainerReport`](memory-store/ts/exploration/index.ts.md#interface-applyExplainerReport) | function | ×1 | ×1 | Applies every usable outcome of `report` in one append; a report applied twice changes nothing the second time. `by`… | `packages/memory-store/ts/exploration/index.ts:377-391` |
| [`recordExplainFailure`](memory-store/ts/exploration/index.ts.md#interface-recordExplainFailure) | function | ×1 | ×1 | Adds one failure to those of `run.ids` that are still open and unexplained; nothing for a clean-up. | `packages/memory-store/ts/exploration/index.ts:394-398` |
| [`reportFinding`](memory-store/ts/exploration/index.ts.md#interface-reportFinding) | function | ×1 | ×2 | Stores what an agent noticed in `repository`, or counts it as one more sighting of the finding it repeats. | `packages/memory-store/ts/exploration/index.ts:290-306` |
| [`resolveFindings`](memory-store/ts/exploration/index.ts.md#interface-resolveFindings) | function | ×1 | ×1 | Marks the findings `ids` resolved, all or none, their verdicts unchanged; a resolution one has already is replaced.… | `packages/memory-store/ts/exploration/index.ts:404-426` |
| [`startExploration`](memory-store/ts/exploration/index.ts.md#interface-startExploration) | function | ×1 | ×1 | Starts the exploration at the memory_store path `exploration`; throws `refused` when it exists already. | `packages/memory-store/ts/exploration/index.ts:193-204` |

**`Evidence`** · `packages/memory-store/ts/exploration/index.ts:52` · re-export · ×1 files · ×3 uses

Defined in [`packages/memory-store/ts/exploration/report-tool.ts`](memory-store/ts/exploration/report-tool.ts.md#interface-Evidence)

**`Evidence`** · `packages/memory-store/ts/exploration/report-tool.ts:20` · type · ×1 files · ×3 uses

```ts
export type Evidence
```

**`Explanation`** · `packages/memory-store/ts/exploration/index.ts:46` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](memory-store/ts/exploration/records.ts.md#interface-Explanation)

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

Defined in [`packages/memory-store/ts/exploration/explainer.ts`](memory-store/ts/exploration/explainer.ts.md#interface-FindingOutcome)

**`FindingReport`** · `packages/memory-store/ts/exploration/index.ts:52` · re-export · ×1 files · ×5 uses

Defined in [`packages/memory-store/ts/exploration/report-tool.ts`](memory-store/ts/exploration/report-tool.ts.md#interface-FindingReport)

**`FindingReport`** · `packages/memory-store/ts/exploration/report-tool.ts:22-28` · interface · ×1 files · ×5 uses

```ts
export interface FindingReport
```

**`REPORTED_EXPLORATION`** · `packages/memory-store/ts/exploration/index.ts:54` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/exploration/reported.ts`](memory-store/ts/exploration/reported.ts.md#interface-REPORTED_EXPLORATION)

**`REPORTED_EXPLORATION`** · `packages/memory-store/ts/exploration/reported.ts:17` · constant · ×1 files · ×2 uses

```ts
export const REPORTED_EXPLORATION
```

The name of the exploration that holds a repository's reported findings.

**`ReportSource`** · `packages/memory-store/ts/exploration/index.ts:54` · re-export · ×1 files · ×2 uses

Defined in [`packages/memory-store/ts/exploration/reported.ts`](memory-store/ts/exploration/reported.ts.md#interface-ReportSource)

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
