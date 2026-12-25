# `packages/memory-store/ts/repo_map/explore/findings.ts`

The rules agents get for reporting problems in the code, the reader of their findings, and where these are stored.

These texts decide what an exploration, a recorded search for problems in a repository, ends up containing. Agents that follow workflows, examine folders or, in a run with an exploration, check map pages all get the same rules for what counts as a finding and in which form to report it.

Consumes:
- The exploration plugin's kinds, ranks and record check, so the kinds and ranks the texts name are those the validation accepts; its other field rules are restated in the texts by hand
- The repository's map store, below which explorations are kept

Provides:
- One wording of the finding rules for all finders, and of the ranks for finders and judges
- The exploration of a run, started when missing and otherwise continued

Invariants:
- The exploration plugin is imported by its package name, as the plugin boundary forbids a relative import
- A finding that breaks a rule is reported as a plain error, not as a store error: the recorded scout runs take a store error for a storage fault and end the run

State:
- Explorations at `<store>/explorations/<name>`; the name must be one path part

Facts:
- The rules that forbid writing to the map are for scouts that read it; a checking scout corrects pages and must not get them
- A continued exploration keeps the goal and yardstick it was started with, while requests to scouts use the texts of this file
- A finding's kind or rank added to the plugin needs its meaning here too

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
| [`FINDINGS_FORM`](#interface-FINDINGS_FORM) | constant | ×3 | ×3 |  | `packages/memory-store/ts/repo_map/explore/findings.ts:133-147` |
| [`FINDING_RULES`](#interface-FINDING_RULES) | constant | ×3 | ×3 |  | `packages/memory-store/ts/repo_map/explore/findings.ts:50-90` |
| [`MAP_RULES`](#interface-MAP_RULES) | constant | ×3 | ×4 | Overrules the scout's standing prompt, for scouts that only read the map. | `packages/memory-store/ts/repo_map/explore/findings.ts:93-102` |
| [`findingsAt`](#interface-findingsAt) | function | ×3 | ×3 | The `findings` list of a report's block; throws an Error naming the entry that breaks a rule. | `packages/memory-store/ts/repo_map/explore/findings.ts:150-152` |
| [`EXPLORATION_GOAL`](#interface-EXPLORATION_GOAL) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/explore/findings.ts:18-19` |
| [`EXPLORATION_YARDSTICK`](#interface-EXPLORATION_YARDSTICK) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/explore/findings.ts:21-25` |
| [`RANK_RULES`](#interface-RANK_RULES) | constant | ×1 | ×1 |  | `packages/memory-store/ts/repo_map/explore/findings.ts:33-37` |
| [`explorationPath`](#interface-explorationPath) | function | ×1 | ×1 | The memory_store path of the exploration `name`; throws for a name that is no valid path part. | `packages/memory-store/ts/repo_map/explore/findings.ts:183-187` |
| [`openRunExploration`](#interface-openRunExploration) | function | ×1 | ×1 | The memory_store path of the run's exploration, which is started when missing and else continued. | `packages/memory-store/ts/repo_map/explore/findings.ts:163-169` |

<a id="interface-FINDINGS_FORM"></a>

**`FINDINGS_FORM`** · `packages/memory-store/ts/repo_map/explore/findings.ts:133-147` · constant · ×3 files · ×3 uses

```ts
export const FINDINGS_FORM: readonly string[]
```

<a id="interface-FINDING_RULES"></a>

**`FINDING_RULES`** · `packages/memory-store/ts/repo_map/explore/findings.ts:50-90` · constant · ×3 files · ×3 uses

```ts
export const FINDING_RULES: readonly string[]
```

<a id="interface-MAP_RULES"></a>

**`MAP_RULES`** · `packages/memory-store/ts/repo_map/explore/findings.ts:93-102` · constant · ×3 files · ×4 uses

```ts
export const MAP_RULES: readonly string[]
```

Overrules the scout's standing prompt, for scouts that only read the map.

<a id="interface-findingsAt"></a>

**`findingsAt`** · `packages/memory-store/ts/repo_map/explore/findings.ts:150-152` · function · ×3 files · ×3 uses

```ts
export function findingsAt(value: unknown, place: string): FindingProposal[]
```

The `findings` list of a report's block; throws an Error naming the entry that breaks a rule.

<a id="interface-EXPLORATION_GOAL"></a>

**`EXPLORATION_GOAL`** · `packages/memory-store/ts/repo_map/explore/findings.ts:18-19` · constant · ×1 files · ×1 uses

```ts
export const EXPLORATION_GOAL
```

<a id="interface-EXPLORATION_YARDSTICK"></a>

**`EXPLORATION_YARDSTICK`** · `packages/memory-store/ts/repo_map/explore/findings.ts:21-25` · constant · ×1 files · ×1 uses

```ts
export const EXPLORATION_YARDSTICK
```

<a id="interface-RANK_RULES"></a>

**`RANK_RULES`** · `packages/memory-store/ts/repo_map/explore/findings.ts:33-37` · constant · ×1 files · ×1 uses

```ts
export const RANK_RULES: readonly string[]
```

<a id="interface-explorationPath"></a>

**`explorationPath`** · `packages/memory-store/ts/repo_map/explore/findings.ts:183-187` · function · ×1 files · ×1 uses

```ts
export function explorationPath(store: ResolvedStore, name: string): string
```

The memory_store path of the exploration `name`; throws for a name that is no valid path part.

<a id="interface-openRunExploration"></a>

**`openRunExploration`** · `packages/memory-store/ts/repo_map/explore/findings.ts:163-169` · function · ×1 files · ×1 uses

```ts
export async function openRunExploration(store: ResolvedStore, name: string): Promise<string>
```

The memory_store path of the run's exploration, which is started when missing and else continued.
