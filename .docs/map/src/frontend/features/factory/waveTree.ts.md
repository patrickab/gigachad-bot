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
| [`waveName`](#interface-waveName) | function | ×3 | ×3 | The last segment of the wave's tag. | `src/frontend/features/factory/waveTree.ts:38-40` |
| [`WaveGroup`](#interface-WaveGroup) | interface | ×2 | ×3 | The waves under one prefix of their tags: `plugin/m1/w1` is in `plugin/m1`, which is in `plugin`, which is in the root… | `src/frontend/features/factory/waveTree.ts:24-35` |
| [`WaveColumn`](#interface-WaveColumn) | type | ×1 | ×3 | `waiting` is the Waiting block of the Working column. | `src/frontend/features/factory/waveTree.ts:5` |
| [`treeOfWaves`](#interface-treeOfWaves) | function | ×1 | ×1 | The root of the waves' groups. Groups and waves sort by name, numbers in it by value (`w2` before `w10`). | `src/frontend/features/factory/waveTree.ts:70-86` |
| [`waveColumn`](#interface-waveColumn) | function | ×1 | ×1 | Null for a wave the board does not show: one being built without a done task (`hasDone`). | `src/frontend/features/factory/waveTree.ts:8-21` |

<a id="interface-waveName"></a>

**`waveName`** · `src/frontend/features/factory/waveTree.ts:38-40` · function · ×3 files · ×3 uses

```ts
export function waveName(wave: Pick<FactoryBoardWave, "tag">): string
```

The last segment of the wave's tag.

<a id="interface-WaveGroup"></a>

**`WaveGroup`** · `src/frontend/features/factory/waveTree.ts:24-35` · interface · ×2 files · ×3 uses

```ts
export interface WaveGroup
```

The waves under one prefix of their tags: `plugin/m1/w1` is in `plugin/m1`, which is in `plugin`, which is in the root "".

<a id="interface-WaveColumn"></a>

**`WaveColumn`** · `src/frontend/features/factory/waveTree.ts:5` · type · ×1 files · ×3 uses

```ts
export type WaveColumn
```

`waiting` is the Waiting block of the Working column.

<a id="interface-treeOfWaves"></a>

**`treeOfWaves`** · `src/frontend/features/factory/waveTree.ts:70-86` · function · ×1 files · ×1 uses

```ts
export function treeOfWaves(waves: readonly FactoryBoardWave[]): WaveGroup
```

The root of the waves' groups. Groups and waves sort by name, numbers in it by value (`w2` before `w10`).

<a id="interface-waveColumn"></a>

**`waveColumn`** · `src/frontend/features/factory/waveTree.ts:8-21` · function · ×1 files · ×1 uses

```ts
export function waveColumn(wave: Pick<FactoryBoardWave, "stage" | "interrupted">, hasDone: boolean): WaveColumn | null
```

Null for a wave the board does not show: one being built without a done task (`hasDone`).
