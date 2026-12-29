# `packages/memory-store/ts/repo_map/explore/findings.ts`

The rules agents get for reporting problems in the code, the check of their findings, and where these are stored.

These texts decide what an exploration, a recorded search for problems in a repository, ends up containing. Agents that follow workflows, examine folders or, in a run with an exploration, check map pages all get the same rules for what counts as a finding, and are pointed to the findings already recorded so that they do not report them as new.

Consumes:
- The exploration plugin's categories, each of which the rules give guidance on
- The plugin's record check, for the rules on a finding that no schema states
- The `code_findings` answer contract: it fixes the form of a finding and says what each category and impact means, so the rule texts here add only what goes beyond it
- The findings of the repository's explorations, read through the plugin
- The repository's map store, below which explorations are kept

Provides:
- One wording of the finding rules and examples for all finders
- The findings of a scout's answer as proposals, refused whole when one breaks a record rule
- Acceptance of a scout's answer: its findings are added to the pass's exploration and the new ones counted; an unreadable answer is refused
- A file of the known findings of all explorations, duplicates left out, and the rules that point a finder to it; no rules when there is no finding
- The exploration of a run, started when missing and otherwise continued
- An exploration's findings, null when it was never started

Invariants:
- The exploration plugin is imported by its package name, as the plugin boundary forbids a relative import
- A finding that breaks a record rule throws an Error naming its place in the answer, so callers can refuse the answer with that reason
- An exploration that cannot be read fails the wording of the request with its name, instead of being left out

State:
- Explorations at `<store>/explorations/<name>`; the name of a run's exploration must be one path part
- `known-findings.txt` in the work directory the caller names

Facts:
- The rules that forbid writing to the map are for scouts that read it; a checking scout corrects pages and must not get them
- A continued exploration keeps the goal and yardstick it was started with, while requests to scouts use the texts of this file
- A category added to the plugin needs its guidance here too; what categories and impacts mean is worded in the answer contract under `agents/contracts`
- Every directory under `explorations/` is read as an exploration, so one without a started exploration fails the run
- The known findings are a file, not text of the request, because there can be hundreds
- Every call reads all explorations again, so a pass calls once and tells each of its scouts the same rules

## Directory

- [`packages/memory-store/ts/repo_map/explore/`](../explore.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../../plugin-kit.ts.md)
- [`packages/memory-store/ts/repo_map/explore/recorded-jobs.ts`](recorded-jobs.ts.md)
- [`packages/memory-store/ts/repo_map/explore/types.ts`](types.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](../store.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/check-pass.ts`](../checks/check-pass.ts.md)
- [`packages/memory-store/ts/repo_map/checks/verdicts.ts`](../checks/verdicts.ts.md)
- [`packages/memory-store/ts/repo_map/explore/decoupling-pass.ts`](decoupling-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/explain-pass.ts`](explain-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/workflow-pass.ts`](workflow-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/populate.ts`](../populate/populate.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FINDING_EXAMPLES`](#interface-FINDING_EXAMPLES) | constant | ×3 | ×3 |  | `packages/memory-store/ts/repo_map/explore/findings.ts:116-125` |
| [`FINDING_RULES`](#interface-FINDING_RULES) | constant | ×3 | ×3 |  | `packages/memory-store/ts/repo_map/explore/findings.ts:39-75` |
| [`knownFindingsRules`](#interface-knownFindingsRules) | function | ×3 | ×3 | What a finder is told about the findings recorded already, which are written into `workDirectory`; no lines when no… | `packages/memory-store/ts/repo_map/explore/findings.ts:159-175` |
| [`MAP_RULES`](#interface-MAP_RULES) | constant | ×2 | ×3 | Overrules the scout's standing prompt for scouts that only read the map. | `packages/memory-store/ts/repo_map/explore/findings.ts:78-87` |
| [`acceptFindings`](#interface-acceptFindings) | function | ×2 | ×2 | Stores the findings of a scout's answer in the pass's exploration and tells `countAdded` how many were new; refuses an… | `packages/memory-store/ts/repo_map/explore/findings.ts:139-153` |
| [`explorationPath`](#interface-explorationPath) | function | ×1 | ×1 | The memory_store path of the exploration `name`; throws for a name that is no valid path part. | `packages/memory-store/ts/repo_map/explore/findings.ts:240-244` |
| [`findingProposals`](#interface-findingProposals) | function | ×1 | ×1 | The findings of a scout's answer as proposals; throws an Error naming the one that breaks a rule beyond the contract. | `packages/memory-store/ts/repo_map/explore/findings.ts:128-136` |
| [`findingsIfStarted`](#interface-findingsIfStarted) | function | ×1 | ×1 | The findings of `exploration`, null when it was never started. | `packages/memory-store/ts/repo_map/explore/findings.ts:225-232` |
| [`isMissingExploration`](#interface-isMissingExploration) | function | ×1 | ×1 | Whether a call on an exploration failed because there is none: never started, or deleted. | `packages/memory-store/ts/repo_map/explore/findings.ts:235-237` |
| [`openRunExploration`](#interface-openRunExploration) | function | ×1 | ×1 | The memory_store path of the run's exploration, which is started when missing and else continued. | `packages/memory-store/ts/repo_map/explore/findings.ts:216-222` |

<a id="interface-FINDING_EXAMPLES"></a>

**`FINDING_EXAMPLES`** · `packages/memory-store/ts/repo_map/explore/findings.ts:116-125` · constant · ×3 files · ×3 uses

```ts
export const FINDING_EXAMPLES: readonly string[]
```

<a id="interface-FINDING_RULES"></a>

**`FINDING_RULES`** · `packages/memory-store/ts/repo_map/explore/findings.ts:39-75` · constant · ×3 files · ×3 uses

```ts
export const FINDING_RULES: readonly string[]
```

<a id="interface-knownFindingsRules"></a>

**`knownFindingsRules`** · `packages/memory-store/ts/repo_map/explore/findings.ts:159-175` · function · ×3 files · ×3 uses

```ts
export async function knownFindingsRules(store: ResolvedStore, workDirectory: string): Promise<string[]>
```

What a finder is told about the findings recorded already, which are written into `workDirectory`;
no lines when no exploration of the repository has a finding.

<a id="interface-MAP_RULES"></a>

**`MAP_RULES`** · `packages/memory-store/ts/repo_map/explore/findings.ts:78-87` · constant · ×2 files · ×3 uses

```ts
export const MAP_RULES: readonly string[]
```

Overrules the scout's standing prompt for scouts that only read the map.

<a id="interface-acceptFindings"></a>

**`acceptFindings`** · `packages/memory-store/ts/repo_map/explore/findings.ts:139-153` · function · ×2 files · ×2 uses

```ts
export function acceptFindings(
  { store, exploration }: Pick<RecordedPass, "store" | "exploration">,
  given: AgentAnswer,
  scoutId: string,
  countAdded: (addedCount: number) => void,
): Promise<ReportVerdict>
```

Stores the findings of a scout's answer in the pass's exploration and tells `countAdded` how many were new; refuses an unreadable answer.

<a id="interface-explorationPath"></a>

**`explorationPath`** · `packages/memory-store/ts/repo_map/explore/findings.ts:240-244` · function · ×1 files · ×1 uses

```ts
export function explorationPath(store: ResolvedStore, name: string): string
```

The memory_store path of the exploration `name`; throws for a name that is no valid path part.

<a id="interface-findingProposals"></a>

**`findingProposals`** · `packages/memory-store/ts/repo_map/explore/findings.ts:128-136` · function · ×1 files · ×1 uses

```ts
export function findingProposals(findings: CodeFindings["findings"]): FindingProposal[]
```

The findings of a scout's answer as proposals; throws an Error naming the one that breaks a rule beyond the contract.

<a id="interface-findingsIfStarted"></a>

**`findingsIfStarted`** · `packages/memory-store/ts/repo_map/explore/findings.ts:225-232` · function · ×1 files · ×1 uses

```ts
export async function findingsIfStarted(store: ResolvedStore, exploration: string): Promise<Finding[] | null>
```

The findings of `exploration`, null when it was never started.

<a id="interface-isMissingExploration"></a>

**`isMissingExploration`** · `packages/memory-store/ts/repo_map/explore/findings.ts:235-237` · function · ×1 files · ×1 uses

```ts
export function isMissingExploration(error: unknown): boolean
```

Whether a call on an exploration failed because there is none: never started, or deleted.

<a id="interface-openRunExploration"></a>

**`openRunExploration`** · `packages/memory-store/ts/repo_map/explore/findings.ts:216-222` · function · ×1 files · ×1 uses

```ts
export async function openRunExploration(store: ResolvedStore, name: string): Promise<string>
```

The memory_store path of the run's exploration, which is started when missing and else continued.
