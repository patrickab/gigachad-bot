# `packages/memory-store/ts/exploration/index.ts`

Library entry of the exploration plugin, published as `memory-store/exploration`: many agents record and judge findings…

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
| [`ExplorationRole`](#interface-ExplorationRole) | type | ×1 | ×1 | A finder adds and lists findings; a judge also settles them. | `packages/memory-store/ts/exploration/index.ts:21` |
| [`ExplorationStart`](#interface-ExplorationStart) | type | ×1 | ×1 |  | `packages/memory-store/ts/exploration/index.ts:22` |
| [`explorationTool`](#interface-explorationTool) | function | ×1 | ×1 | The tool `exploration` through which an agent of `role` works on a started exploration. | `packages/memory-store/ts/exploration/index.ts:78-81` |
| [`renderReport`](#interface-renderReport) | function | ×1 | ×1 | The report of a started exploration as Markdown. | `packages/memory-store/ts/exploration/index.ts:84-87` |
| [`startExploration`](#interface-startExploration) | function | ×1 | ×1 | Starts the exploration at the memory_store path `exploration`; throws `refused` when it exists already. | `packages/memory-store/ts/exploration/index.ts:64-75` |
| [`Exploration`](records.ts.md#interface-Exploration) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:18` |
| [`FINDING_KINDS`](records.ts.md#interface-FINDING_KINDS) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:18` |
| [`Finding`](records.ts.md#interface-Finding) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:18` |
| [`RANKS`](records.ts.md#interface-RANKS) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:18` |
| [`STATUSES`](records.ts.md#interface-STATUSES) | re-export | ×0 | ×0 | from packages/memory-store/ts/exploration/records.ts | `packages/memory-store/ts/exploration/index.ts:18` |

<a id="interface-ExplorationRole"></a>

**`ExplorationRole`** · `packages/memory-store/ts/exploration/index.ts:21` · type · ×1 files · ×1 uses

```ts
export type ExplorationRole
```

A finder adds and lists findings; a judge also settles them.

<a id="interface-ExplorationStart"></a>

**`ExplorationStart`** · `packages/memory-store/ts/exploration/index.ts:22` · type · ×1 files · ×1 uses

```ts
export type ExplorationStart
```

<a id="interface-explorationTool"></a>

**`explorationTool`** · `packages/memory-store/ts/exploration/index.ts:78-81` · function · ×1 files · ×1 uses

```ts
export async function explorationTool(exploration: string, role: ExplorationRole, options: StoreOptions = {}): Promise<RecordTool>
```

The tool `exploration` through which an agent of `role` works on a started exploration.

<a id="interface-renderReport"></a>

**`renderReport`** · `packages/memory-store/ts/exploration/index.ts:84-87` · function · ×1 files · ×1 uses

```ts
export async function renderReport(exploration: string, options: StoreOptions = {}): Promise<string>
```

The report of a started exploration as Markdown.

<a id="interface-startExploration"></a>

**`startExploration`** · `packages/memory-store/ts/exploration/index.ts:64-75` · function · ×1 files · ×1 uses

```ts
export async function startExploration(exploration: string, start: ExplorationStart, options: StoreOptions = {}): Promise<void>
```

Starts the exploration at the memory_store path `exploration`; throws `refused` when it exists already.

<a id="interface-Exploration"></a>

**`Exploration`** · `packages/memory-store/ts/exploration/index.ts:18` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-Exploration)

<a id="interface-FINDING_KINDS"></a>

**`FINDING_KINDS`** · `packages/memory-store/ts/exploration/index.ts:18` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-FINDING_KINDS)

<a id="interface-Finding"></a>

**`Finding`** · `packages/memory-store/ts/exploration/index.ts:18` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-Finding)

<a id="interface-RANKS"></a>

**`RANKS`** · `packages/memory-store/ts/exploration/index.ts:18` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-RANKS)

<a id="interface-STATUSES"></a>

**`STATUSES`** · `packages/memory-store/ts/exploration/index.ts:18` · re-export · ×0 files · ×0 uses

Defined in [`packages/memory-store/ts/exploration/records.ts`](records.ts.md#interface-STATUSES)
