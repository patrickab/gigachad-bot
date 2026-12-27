# `src/frontend/features/factory/waveTree.ts`

Decides which board column a factory wave belongs to and nests waves by track and milestone

A wave is a group of tasks reviewed and merged together; its tag, such as `plugin/m1/w1`, names the track and milestone it belongs to. The board uses this to place the waves and to total their progress and spend.

Consumes:
- The rows of the factory's waves: stage, interruption, tag, creation time and usage

Provides:
- A tree of tag prefixes with the number of waves, merged waves and summed usage at each level

Facts:
- A building wave has no column until one of its tasks is done, unless it is interrupted: until then only its task cards show
- `waiting` is not a column of its own: the board draws it at the top of Working
- Any stage not listed counts as merging, so a new factory stage lands there
- The tree is built per column, so a track's counts cover only its waves in that column
- Names sort numbers by value: `w2` comes before `w10`

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)

## Imported by

- [`src/frontend/features/factory/FactoryBoard.tsx`](FactoryBoard.tsx.md)
- [`src/frontend/features/factory/WaveTree.tsx`](WaveTree.tsx.md)
- [`src/frontend/features/mobile/factory/FactoryRows.tsx`](../mobile/factory/FactoryRows.tsx.md)
- [`src/frontend/features/mobile/factory/WaveScreen.tsx`](../mobile/factory/WaveScreen.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`waveName`](#interface-waveName) | function | ×3 | ×3 | The last segment of a wave's tag: its name on its tasks' cards. | `src/frontend/features/factory/waveTree.ts:44-46` |
| [`WaveGroup`](#interface-WaveGroup) | interface | ×2 | ×3 | One prefix of the waves' tags: `plugin` and `plugin/m1` of `plugin/m1/w1`, the root the empty prefix. | `src/frontend/features/factory/waveTree.ts:30-41` |
| [`WaveColumn`](#interface-WaveColumn) | type | ×1 | ×3 | The board columns a wave's container sits in: Working holds only tasks. | `src/frontend/features/factory/waveTree.ts:7` |
| [`treeOfWaves`](#interface-treeOfWaves) | function | ×1 | ×1 | The waves as a tree: a group per tag prefix, nested, each wave in the group of its prefix (a one-segment tag at the… | `src/frontend/features/factory/waveTree.ts:79-95` |
| [`waveColumn`](#interface-waveColumn) | function | ×1 | ×1 | The column of a wave's container, null while it has none: a building wave shows only once a task of it is done.… | `src/frontend/features/factory/waveTree.ts:14-27` |

<a id="interface-waveName"></a>

**`waveName`** · `src/frontend/features/factory/waveTree.ts:44-46` · function · ×3 files · ×3 uses

```ts
export function waveName(wave: Pick<FactoryBoardWave, "tag">): string
```

The last segment of a wave's tag: its name on its tasks' cards.

<a id="interface-WaveGroup"></a>

**`WaveGroup`** · `src/frontend/features/factory/waveTree.ts:30-41` · interface · ×2 files · ×3 uses

```ts
export interface WaveGroup
```

One prefix of the waves' tags: `plugin` and `plugin/m1` of `plugin/m1/w1`, the root the empty prefix.

<a id="interface-WaveColumn"></a>

**`WaveColumn`** · `src/frontend/features/factory/waveTree.ts:7` · type · ×1 files · ×3 uses

```ts
export type WaveColumn
```

The board columns a wave's container sits in: Working holds only tasks.

<a id="interface-treeOfWaves"></a>

**`treeOfWaves`** · `src/frontend/features/factory/waveTree.ts:79-95` · function · ×1 files · ×1 uses

```ts
export function treeOfWaves(waves: readonly FactoryBoardWave[]): WaveGroup
```

The waves as a tree: a group per tag prefix, nested, each wave in the group of its prefix (a one-segment tag at the
root). Groups and waves sort by name, numbers by value (`w2` before `w10`).

<a id="interface-waveColumn"></a>

**`waveColumn`** · `src/frontend/features/factory/waveTree.ts:14-27` · function · ×1 files · ×1 uses

```ts
export function waveColumn(wave: Pick<FactoryBoardWave, "stage" | "interrupted">, hasDone: boolean): WaveColumn | null
```

The column of a wave's container, null while it has none: a building wave shows only once a task of it is done.
Interrupted and `blocked` (a rejected wave too, with reason `rejected`) waits, being built, reviewed,
merged or queued behind other waves is the wave in Merging, `merged` and `cancelled` are finished.
