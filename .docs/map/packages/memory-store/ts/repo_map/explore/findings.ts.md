# `packages/memory-store/ts/repo_map/explore/findings.ts`

The rules agents get for reporting problems in the code, the reader of their findings, and where these are stored.

These texts decide what an exploration, a recorded search for problems in a repository, ends up containing. Agents that follow workflows, examine folders or, in a run with an exploration, check map pages all get the same rules for what counts as a finding and in which form to report it, and are pointed to the findings already recorded so that they do not report them as new.

Consumes:
- The exploration plugin's kinds, ranks and record check, so the kinds and ranks the texts name are those the validation accepts; its other field rules are restated in the texts by hand
- The findings of the repository's explorations, read through the plugin
- The repository's map store, below which explorations are kept

Provides:
- One wording of the finding rules for all finders, and of the ranks for finders and judges
- A file of the known findings of all explorations, duplicates left out, and the rules that point a finder to it; no rules when there is no finding
- The exploration of a run, started when missing and otherwise continued

Invariants:
- The exploration plugin is imported by its package name, as the plugin boundary forbids a relative import
- A finding that breaks a rule is reported as a plain error, not as a store error: the recorded scout runs take a store error for a storage fault and end the run
- An exploration that cannot be read fails the wording of the request with its name, instead of being left out

State:
- Explorations at `<store>/explorations/<name>`; the name of a run's exploration must be one path part
- `known-findings.txt` in the work directory the caller names

Facts:
- The rules that forbid writing to the map are for scouts that read it; a checking scout corrects pages and must not get them
- A continued exploration keeps the goal and yardstick it was started with, while requests to scouts use the texts of this file
- A finding's kind or rank added to the plugin needs its meaning here too
- Every directory under `explorations/` is read as an exploration, so one without a started exploration fails the run
- The known findings are a file, not text of the request, because there can be hundreds
- Every call reads all explorations again, so a pass calls once and tells each of its scouts the same rules

## Directory

- [`packages/memory-store/ts/repo_map/explore/`](../explore.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../../plugin-kit.ts.md)
- [`packages/memory-store/ts/repo_map/scouting/report-block.ts`](../scouting/report-block.ts.md)
- [`packages/memory-store/ts/repo_map/store.ts`](../store.ts.md)

## Imported by

- [`packages/memory-store/ts/repo_map/checks/check-pass.ts`](../checks/check-pass.ts.md)
- [`packages/memory-store/ts/repo_map/checks/verdicts.ts`](../checks/verdicts.ts.md)
- [`packages/memory-store/ts/repo_map/explore/decoupling-pass.ts`](decoupling-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/judge-pass.ts`](judge-pass.ts.md)
- [`packages/memory-store/ts/repo_map/explore/workflow-pass.ts`](workflow-pass.ts.md)
- [`packages/memory-store/ts/repo_map/populate/populate.ts`](../populate/populate.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`FINDINGS_FORM`](#interface-FINDINGS_FORM) | constant | ×3 | ×3 |  | `packages/memory-store/ts/repo_map/explore/findings.ts:141-155` |
| [`FINDING_RULES`](#interface-FINDING_RULES) | constant | ×3 | ×3 |  | `packages/memory-store/ts/repo_map/explore/findings.ts:58-98` |
| [`MAP_RULES`](#interface-MAP_RULES) | constant | ×3 | ×4 | Overrules the scout's standing prompt, for scouts that only read the map. | `packages/memory-store/ts/repo_map/explore/findings.ts:101-110` |
| [`findingsAt`](#interface-findingsAt) | function | ×3 | ×3 | The `findings` list of a report's block; throws an Error naming the entry that breaks a rule. | `packages/memory-store/ts/repo_map/explore/findings.ts:158-160` |
| [`knownFindingsRules`](#interface-knownFindingsRules) | function | ×3 | ×3 | What a finder is told about the findings recorded already, which are written into `workDirectory`; no lines when no… | `packages/memory-store/ts/repo_map/explore/findings.ts:174-190` |
| [`EXPLORATION_GOAL`](#interface-EXPLORATION_GOAL) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/explore/findings.ts:26-27` |
| [`EXPLORATION_YARDSTICK`](#interface-EXPLORATION_YARDSTICK) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/explore/findings.ts:29-33` |
| [`RANK_RULES`](#interface-RANK_RULES) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/explore/findings.ts:41-45` |
| [`explorationPath`](#interface-explorationPath) | function | ×1 | ×1 | The memory_store path of the exploration `name`; throws for a name that is no valid path part. | `packages/memory-store/ts/repo_map/explore/findings.ts:251-255` |
| [`openRunExploration`](#interface-openRunExploration) | function | ×1 | ×1 | The memory_store path of the run's exploration, which is started when missing and else continued. | `packages/memory-store/ts/repo_map/explore/findings.ts:231-237` |

<a id="interface-FINDINGS_FORM"></a>

**`FINDINGS_FORM`** · `packages/memory-store/ts/repo_map/explore/findings.ts:141-155` · constant · ×3 files · ×3 uses

```ts
export const FINDINGS_FORM: readonly string[]
```

<a id="interface-FINDING_RULES"></a>

**`FINDING_RULES`** · `packages/memory-store/ts/repo_map/explore/findings.ts:58-98` · constant · ×3 files · ×3 uses

```ts
export const FINDING_RULES: readonly string[]
```

<a id="interface-MAP_RULES"></a>

**`MAP_RULES`** · `packages/memory-store/ts/repo_map/explore/findings.ts:101-110` · constant · ×3 files · ×4 uses

```ts
export const MAP_RULES: readonly string[]
```

Overrules the scout's standing prompt, for scouts that only read the map.

<a id="interface-findingsAt"></a>

**`findingsAt`** · `packages/memory-store/ts/repo_map/explore/findings.ts:158-160` · function · ×3 files · ×3 uses

```ts
export function findingsAt(value: unknown, place: string): FindingProposal[]
```

The `findings` list of a report's block; throws an Error naming the entry that breaks a rule.

<a id="interface-knownFindingsRules"></a>

**`knownFindingsRules`** · `packages/memory-store/ts/repo_map/explore/findings.ts:174-190` · function · ×3 files · ×3 uses

```ts
export async function knownFindingsRules(store: ResolvedStore, workDirectory: string): Promise<string[]>
```

What a finder is told about the findings recorded already, which are written into `workDirectory`;
no lines when no exploration of the repository has a finding.

<a id="interface-EXPLORATION_GOAL"></a>

**`EXPLORATION_GOAL`** · `packages/memory-store/ts/repo_map/explore/findings.ts:26-27` · constant · ×1 files · ×1 uses

```ts
export const EXPLORATION_GOAL
```

<a id="interface-EXPLORATION_YARDSTICK"></a>

**`EXPLORATION_YARDSTICK`** · `packages/memory-store/ts/repo_map/explore/findings.ts:29-33` · constant · ×1 files · ×1 uses

```ts
export const EXPLORATION_YARDSTICK
```

<a id="interface-RANK_RULES"></a>

**`RANK_RULES`** · `packages/memory-store/ts/repo_map/explore/findings.ts:41-45` · constant · ×1 files · ×1 uses

```ts
export const RANK_RULES: readonly string[]
```

<a id="interface-explorationPath"></a>

**`explorationPath`** · `packages/memory-store/ts/repo_map/explore/findings.ts:251-255` · function · ×1 files · ×1 uses

```ts
export function explorationPath(store: ResolvedStore, name: string): string
```

The memory_store path of the exploration `name`; throws for a name that is no valid path part.

<a id="interface-openRunExploration"></a>

**`openRunExploration`** · `packages/memory-store/ts/repo_map/explore/findings.ts:231-237` · function · ×1 files · ×1 uses

```ts
export async function openRunExploration(store: ResolvedStore, name: string): Promise<string>
```

The memory_store path of the run's exploration, which is started when missing and else continued.
