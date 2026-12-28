# `packages/memory-store/ts/repo_map/explore`

Runs agents that explore a repository for problems and check what was found, and remembers their jobs across aborts.

An exploration is one named search through a repository; its findings are kept by the exploration plugin of memory-store, while this directory keeps which agent worked on what. `repo-map populate` goes over the ordered list of passes in `index.ts`; each pass runs, plans, words its own section of the report and tells whether it is complete. The workflow pass has one agent list the main workflows and a fresh one follow each across all modules. The decoupling pass gives agents the folders that imports and git history show as coupled. The agents that follow or examine are also pointed to a file of the findings already recorded in the repository's explorations, when there are any, so that they do not record them again.

The explain pass then hands each due finding to an explainer, an agent told to refute it, which confirms, rejects, closes or merges it and explains the critical and high ones; the plugin words its request and applies its answer. All three passes start their agents through `recorded-jobs.ts`, which logs each one in the map's store and closes the entry only after the pass has taken over the report or the agent ended without a usable one. An unusable or incomplete report gets one retry; an error while a readable report is stored ends the run and leaves the entry open. In a later run of the same exploration each pass first collects its own open agents, and work whose agent may still run gets no second one. What is left to do follows from the log for workflows and folders, and from the stored findings for the explainers.

## Boundaries

- The exploration plugin of memory-store is imported by its package name, because the plugin boundary forbids a relative import

## Where to change

- Add an exploring pass, or change the order they run in: `packages/memory-store/ts/repo_map/explore/index.ts`, `packages/memory-store/ts/repo_map/explore/types.ts`
- Change what counts as a finding, its categories and impacts, the form of findings in a report, or what agents are told about known findings and using the map: `packages/memory-store/ts/repo_map/explore/findings.ts`
- Add a kind of coupling fact, or change how often files must change together to count as coupled: `packages/memory-store/ts/repo_map/explore/coupling.ts`
- Change which workflows are listed, how many, or how an agent follows one: `packages/memory-store/ts/repo_map/explore/workflow-pass.ts`
- Change how many findings one explainer gets, how they are grouped, or what the run reports about them: `packages/memory-store/ts/repo_map/explore/explain-pass.ts`
- Change how agents of an aborted run are collected, or when a failed job is retried: `packages/memory-store/ts/repo_map/explore/recorded-jobs.ts`, `packages/memory-store/ts/repo_map/explore/records.ts`

## Parent

- [`packages/memory-store/ts/repo_map/`](../repo_map.md)

## Contents

| Name                                                  | Description |
| ----------------------------------------------------- | --- |
| [`coupling.ts`](explore/coupling.ts.md)               | Computes how a repository's folders depend on each other, from imports and from files that change together in git. |
| [`decoupling-pass.ts`](explore/decoupling-pass.ts.md) | Has agents examine a repository's folders for mixed concerns and missing boundaries, and records what they find. |
| [`explain-pass.ts`](explore/explain-pass.ts.md)       | The exploring pass that has explainer agents judge each due finding against the source and rate or close it. |
| [`findings.ts`](explore/findings.ts.md)               | The rules agents get for reporting problems in the code, the reader of their findings, and where these are stored. |
| [`index.ts`](explore/index.ts.md)                     | The exploring passes of `repo-map populate` in the order they run: the one list a new pass is added to. |
| [`recorded-jobs.ts`](explore/recorded-jobs.ts.md)     | Runs exploring agents so that their work survives an aborted run: a later run collects what was left open. |
| [`records.ts`](explore/records.ts.md)                 | Remembers which agent explored what in a repository, so later runs skip finished work and collect open work. |
| [`types.ts`](explore/types.ts.md)                     | Shared data shapes for exploring a repository with agents: what a pass is, its plan and result, and recorded jobs. |
| [`workflow-pass.ts`](explore/workflow-pass.ts.md)     | Has agents list a repository's main workflows and follow each through all modules, recording problems they find. |

## Imports from

- [`packages/memory-store/ts/`](../../ts.md)
- [`packages/memory-store/ts/repo_map/`](../repo_map.md)
- [`packages/memory-store/ts/repo_map/notes/`](notes.md)
- [`packages/memory-store/ts/repo_map/scouting/`](scouting.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/`](checks.md)
- [`packages/memory-store/ts/repo_map/cli/`](cli.md)
- [`packages/memory-store/ts/repo_map/populate/`](populate.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EXPLORING_PASSES`](explore/index.ts.md#interface-EXPLORING_PASSES) | constant | ×2 | ×2 | The explainers come last, so that they see what every finder of the run found | `packages/memory-store/ts/repo_map/explore/index.ts:8` |
| [`ExploringPass`](explore/types.ts.md#interface-ExploringPass) | interface | ×2 | ×3 | One exploring pass. `planLines` and `outcomeLines` take what its own `plan` and `run` answered. | `packages/memory-store/ts/repo_map/explore/types.ts:148-159` |
| [`ExplorePassOptions`](explore/types.ts.md#interface-ExplorePassOptions) | interface | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/explore/types.ts:132-139` |
| [`ExplorePlanOptions`](explore/types.ts.md#interface-ExplorePlanOptions) | type | ×1 | ×1 | Planning starts no scout and writes nothing. | `packages/memory-store/ts/repo_map/explore/types.ts:142` |
| [`ExploringPassName`](explore/types.ts.md#interface-ExploringPassName) | type | ×1 | ×1 | What `--only` calls the exploring passes. | `packages/memory-store/ts/repo_map/explore/types.ts:145` |
| [`FINDINGS_FORM`](explore/findings.ts.md#interface-FINDINGS_FORM) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/explore/findings.ts:129-146` |
| [`FINDING_RULES`](explore/findings.ts.md#interface-FINDING_RULES) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/explore/findings.ts:49-88` |
| [`explorationPath`](explore/findings.ts.md#interface-explorationPath) | function | ×1 | ×1 | The memory_store path of the exploration `name`; throws for a name that is no valid path part. | `packages/memory-store/ts/repo_map/explore/findings.ts:253-257` |
| [`findingsAt`](explore/findings.ts.md#interface-findingsAt) | function | ×1 | ×1 | The `findings` list of a report's block; throws an Error naming the entry that breaks a rule. | `packages/memory-store/ts/repo_map/explore/findings.ts:149-151` |
| [`knownFindingsRules`](explore/findings.ts.md#interface-knownFindingsRules) | function | ×1 | ×1 | What a finder is told about the findings recorded already, which are written into `workDirectory`; no lines when no… | `packages/memory-store/ts/repo_map/explore/findings.ts:176-192` |
| [`openRunExploration`](explore/findings.ts.md#interface-openRunExploration) | function | ×1 | ×1 | The memory_store path of the run's exploration, which is started when missing and else continued. | `packages/memory-store/ts/repo_map/explore/findings.ts:233-239` |

**`EXPLORING_PASSES`** · `packages/memory-store/ts/repo_map/explore/index.ts:8` · constant · ×2 files · ×2 uses

```ts
export const EXPLORING_PASSES: readonly ExploringPass[]
```

The explainers come last, so that they see what every finder of the run found

**`ExploringPass`** · `packages/memory-store/ts/repo_map/explore/types.ts:148-159` · interface · ×2 files · ×3 uses

```ts
export interface ExploringPass<Plan = unknown, Outcome = unknown>
```

One exploring pass. `planLines` and `outcomeLines` take what its own `plan` and `run` answered.

**`ExplorePassOptions`** · `packages/memory-store/ts/repo_map/explore/types.ts:132-139` · interface · ×1 files · ×1 uses

```ts
export interface ExplorePassOptions
```

**`ExplorePlanOptions`** · `packages/memory-store/ts/repo_map/explore/types.ts:142` · type · ×1 files · ×1 uses

```ts
export type ExplorePlanOptions
```

Planning starts no scout and writes nothing.

**`ExploringPassName`** · `packages/memory-store/ts/repo_map/explore/types.ts:145` · type · ×1 files · ×1 uses

```ts
export type ExploringPassName
```

What `--only` calls the exploring passes.

**`FINDINGS_FORM`** · `packages/memory-store/ts/repo_map/explore/findings.ts:129-146` · constant · ×1 files · ×1 uses

```ts
export const FINDINGS_FORM: readonly string[]
```

**`FINDING_RULES`** · `packages/memory-store/ts/repo_map/explore/findings.ts:49-88` · constant · ×1 files · ×1 uses

```ts
export const FINDING_RULES: readonly string[]
```

**`explorationPath`** · `packages/memory-store/ts/repo_map/explore/findings.ts:253-257` · function · ×1 files · ×1 uses

```ts
export function explorationPath(store: ResolvedStore, name: string): string
```

The memory_store path of the exploration `name`; throws for a name that is no valid path part.

**`findingsAt`** · `packages/memory-store/ts/repo_map/explore/findings.ts:149-151` · function · ×1 files · ×1 uses

```ts
export function findingsAt(value: unknown, place: string): FindingProposal[]
```

The `findings` list of a report's block; throws an Error naming the entry that breaks a rule.

**`knownFindingsRules`** · `packages/memory-store/ts/repo_map/explore/findings.ts:176-192` · function · ×1 files · ×1 uses

```ts
export async function knownFindingsRules(store: ResolvedStore, workDirectory: string): Promise<string[]>
```

What a finder is told about the findings recorded already, which are written into `workDirectory`;
no lines when no exploration of the repository has a finding.

**`openRunExploration`** · `packages/memory-store/ts/repo_map/explore/findings.ts:233-239` · function · ×1 files · ×1 uses

```ts
export async function openRunExploration(store: ResolvedStore, name: string): Promise<string>
```

The memory_store path of the run's exploration, which is started when missing and else continued.
