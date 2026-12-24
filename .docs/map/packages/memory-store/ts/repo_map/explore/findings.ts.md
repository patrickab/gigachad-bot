# `packages/memory-store/ts/repo_map/explore/findings.ts`

What every scout of an exploring run is told about findings, how its findings are read, and where they are kept.

## Directory

- [`packages/memory-store/ts/repo_map/explore/`](../explore.md)

## Imports

- [`packages/memory-store/ts/plugin-kit.ts`](../../plugin-kit.ts.md)
- [`packages/memory-store/ts/repo_map/populate/report-block.ts`](../populate/report-block.ts.md)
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
