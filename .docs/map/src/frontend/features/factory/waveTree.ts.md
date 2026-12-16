# `src/frontend/features/factory/waveTree.ts`

The board's waves. Consumes the factory's waves (`waves.list`), provides the column a wave's container sits in…

## Directory

- [`src/frontend/features/factory/`](../factory.md)

## Imports

- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)

## Imported by

- [`src/frontend/features/factory/FactoryBoard.tsx`](FactoryBoard.tsx.md)
- [`src/frontend/features/factory/WaveTree.tsx`](WaveTree.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WaveGroup`](#interface-WaveGroup) | interface | ×2 | ×3 | One prefix of the waves' tags: `plugin` and `plugin/m1` of `plugin/m1/w1`, the root the empty prefix. | `src/frontend/features/factory/waveTree.ts:30-43` |
| [`WaveColumn`](#interface-WaveColumn) | type | ×1 | ×3 | The board columns a wave's container sits in: Working holds only tasks. | `src/frontend/features/factory/waveTree.ts:7` |
| [`descriptionPath`](#interface-descriptionPath) | function | ×1 | ×1 | The memory_store document describing the track, milestone or wave at tag `path`. | `src/frontend/features/factory/waveTree.ts:101-103` |
| [`descriptionTitle`](#interface-descriptionTitle) | function | ×1 | ×1 | A description's title: its first non-empty line without markdown heading marks, null when it has none. | `src/frontend/features/factory/waveTree.ts:106-109` |
| [`treeOfWaves`](#interface-treeOfWaves) | function | ×1 | ×1 | The waves as a tree: a group per tag prefix, nested, each wave in the group of its prefix (a one-segment tag at the… | `src/frontend/features/factory/waveTree.ts:82-98` |
| [`waveColumn`](#interface-waveColumn) | function | ×1 | ×1 | The column of a wave's container, null while it has none: a building wave shows only once a task of it is done.… | `src/frontend/features/factory/waveTree.ts:14-27` |
| [`waveName`](#interface-waveName) | function | ×1 | ×1 | The last segment of a wave's tag: its name on its tasks' cards. | `src/frontend/features/factory/waveTree.ts:46-48` |

<a id="interface-WaveGroup"></a>

**`WaveGroup`** · `src/frontend/features/factory/waveTree.ts:30-43` · interface · ×2 files · ×3 uses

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

<a id="interface-descriptionPath"></a>

**`descriptionPath`** · `src/frontend/features/factory/waveTree.ts:101-103` · function · ×1 files · ×1 uses

```ts
export function descriptionPath(path: string): string
```

The memory_store document describing the track, milestone or wave at tag `path`.

<a id="interface-descriptionTitle"></a>

**`descriptionTitle`** · `src/frontend/features/factory/waveTree.ts:106-109` · function · ×1 files · ×1 uses

```ts
export function descriptionTitle(text: string): string | null
```

A description's title: its first non-empty line without markdown heading marks, null when it has none.

<a id="interface-treeOfWaves"></a>

**`treeOfWaves`** · `src/frontend/features/factory/waveTree.ts:82-98` · function · ×1 files · ×1 uses

```ts
export function treeOfWaves(waves: readonly FactoryWave[]): WaveGroup
```

The waves as a tree: a group per tag prefix, nested, each wave in the group of its prefix (a one-segment tag at the
root). Groups and waves sort by name, numbers by value (`w2` before `w10`).

<a id="interface-waveColumn"></a>

**`waveColumn`** · `src/frontend/features/factory/waveTree.ts:14-27` · function · ×1 files · ×1 uses

```ts
export function waveColumn(wave: Pick<FactoryWave, "stage" | "interrupted">, hasDone: boolean): WaveColumn | null
```

The column of a wave's container, null while it has none: a building wave shows only once a task of it is done.
Interrupted and `blocked` (a rejected wave too, with reason `rejected`) waits, being built, reviewed,
merged or queued behind other waves is the wave in Merging, `merged` and `cancelled` are finished.

<a id="interface-waveName"></a>

**`waveName`** · `src/frontend/features/factory/waveTree.ts:46-48` · function · ×1 files · ×1 uses

```ts
export function waveName(wave: Pick<FactoryWave, "tag">): string
```

The last segment of a wave's tag: its name on its tasks' cards.
