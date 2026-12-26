# `src/frontend/features/factory-panel/waveAnalytics.ts`

Wave analytics table model (no React): the columns of a `waves.table` answer, their cell texts and the row sort.

## Directory

- [`src/frontend/features/factory-panel/`](../factory-panel.md)

## Imports

- [`src/frontend/features/factory-panel/sortedByValue.ts`](sortedByValue.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/factory-panel/WaveAnalytics.tsx`](WaveAnalytics.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WaveSort`](#interface-WaveSort) | type | ×1 | ×1 |  | `src/frontend/features/factory-panel/waveAnalytics.ts:23` |
| [`nextWaveSort`](#interface-nextWaveSort) | function | ×1 | ×1 | Another column or none -> asc; same column asc -> desc; desc -> asc. | `src/frontend/features/factory-panel/waveAnalytics.ts:85-88` |
| [`roleSumCellText`](#interface-roleSumCellText) | function | ×1 | ×1 | A role's sum under `column`: the role with its count, its figures, nothing under name, id and tier. | `src/frontend/features/factory-panel/waveAnalytics.ts:79-82` |
| [`sortedWaveRows`](#interface-sortedWaveRows) | function | ×1 | ×1 | Stable; unknown and absent values last in both directions; a sort by a column not in `columns` keeps the answer's order. | `src/frontend/features/factory-panel/waveAnalytics.ts:91-95` |
| [`waveCellText`](#interface-waveCellText) | function | ×1 | ×1 |  | `src/frontend/features/factory-panel/waveAnalytics.ts:73-76` |
| [`waveColumns`](#interface-waveColumns) | function | ×1 | ×1 | Identity, tokens by kind, tokens by each tool a row called (by name), cost. | `src/frontend/features/factory-panel/waveAnalytics.ts:57-60` |
| [`WaveColumn`](#interface-WaveColumn) | type | ×0 | ×0 |  | `src/frontend/features/factory-panel/waveAnalytics.ts:19-21` |

<a id="interface-WaveSort"></a>

**`WaveSort`** · `src/frontend/features/factory-panel/waveAnalytics.ts:23` · type · ×1 files · ×1 uses

```ts
export type WaveSort
```

<a id="interface-nextWaveSort"></a>

**`nextWaveSort`** · `src/frontend/features/factory-panel/waveAnalytics.ts:85-88` · function · ×1 files · ×1 uses

```ts
export function nextWaveSort(sort: WaveSort, key: string): WaveSort
```

Another column or none -> asc; same column asc -> desc; desc -> asc.

<a id="interface-roleSumCellText"></a>

**`roleSumCellText`** · `src/frontend/features/factory-panel/waveAnalytics.ts:79-82` · function · ×1 files · ×1 uses

```ts
export function roleSumCellText(role: AgentType, sum: RoleSum, column: WaveColumn): string
```

A role's sum under `column`: the role with its count, its figures, nothing under name, id and tier.

<a id="interface-sortedWaveRows"></a>

**`sortedWaveRows`** · `src/frontend/features/factory-panel/waveAnalytics.ts:91-95` · function · ×1 files · ×1 uses

```ts
export function sortedWaveRows(rows: readonly WaveTableRow[], columns: readonly WaveColumn[], sort: WaveSort): WaveTableRow[]
```

Stable; unknown and absent values last in both directions; a sort by a column not in `columns` keeps the answer's order.

<a id="interface-waveCellText"></a>

**`waveCellText`** · `src/frontend/features/factory-panel/waveAnalytics.ts:73-76` · function · ×1 files · ×1 uses

```ts
export function waveCellText(row: WaveTableRow, column: WaveColumn): string
```

<a id="interface-waveColumns"></a>

**`waveColumns`** · `src/frontend/features/factory-panel/waveAnalytics.ts:57-60` · function · ×1 files · ×1 uses

```ts
export function waveColumns(rows: readonly WaveTableRow[]): WaveColumn[]
```

Identity, tokens by kind, tokens by each tool a row called (by name), cost.

<a id="interface-WaveColumn"></a>

**`WaveColumn`** · `src/frontend/features/factory-panel/waveAnalytics.ts:19-21` · type · ×0 files · ×0 uses

```ts
export type WaveColumn
```
