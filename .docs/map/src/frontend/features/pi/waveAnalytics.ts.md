# `src/frontend/features/pi/waveAnalytics.ts`

Wave analytics table model (no React): the columns of a `waves.table` answer, their cell texts and the row sort.

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/agentsTable.ts`](agentsTable.ts.md)
- [`src/frontend/features/pi/sortedByValue.ts`](sortedByValue.ts.md)
- [`src/frontend/features/pi/subagents.ts`](subagents.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/pi/WaveAnalytics.tsx`](WaveAnalytics.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`WaveSort`](#interface-WaveSort) | type | ×1 | ×1 |  | `src/frontend/features/pi/waveAnalytics.ts:24` |
| [`nextWaveSort`](#interface-nextWaveSort) | function | ×1 | ×1 | Another column or none -> asc; same column asc -> desc; desc -> asc. | `src/frontend/features/pi/waveAnalytics.ts:86-89` |
| [`roleSumCellText`](#interface-roleSumCellText) | function | ×1 | ×1 | A role's sum under `column`: the role with its count, its figures, nothing under name, id and tier. | `src/frontend/features/pi/waveAnalytics.ts:80-83` |
| [`sortedWaveRows`](#interface-sortedWaveRows) | function | ×1 | ×1 | Stable; unknown and absent values last in both directions; a sort by a column not in `columns` keeps the answer's order. | `src/frontend/features/pi/waveAnalytics.ts:92-96` |
| [`waveCellText`](#interface-waveCellText) | function | ×1 | ×1 |  | `src/frontend/features/pi/waveAnalytics.ts:74-77` |
| [`waveColumns`](#interface-waveColumns) | function | ×1 | ×1 | Identity, tokens by kind, tokens by each tool a row called (by name), cost. | `src/frontend/features/pi/waveAnalytics.ts:58-61` |
| [`WaveColumn`](#interface-WaveColumn) | type | ×0 | ×0 |  | `src/frontend/features/pi/waveAnalytics.ts:20-22` |

<a id="interface-WaveSort"></a>

**`WaveSort`** · `src/frontend/features/pi/waveAnalytics.ts:24` · type · ×1 files · ×1 uses

```ts
export type WaveSort
```

<a id="interface-nextWaveSort"></a>

**`nextWaveSort`** · `src/frontend/features/pi/waveAnalytics.ts:86-89` · function · ×1 files · ×1 uses

```ts
export function nextWaveSort(sort: WaveSort, key: string): WaveSort
```

Another column or none -> asc; same column asc -> desc; desc -> asc.

<a id="interface-roleSumCellText"></a>

**`roleSumCellText`** · `src/frontend/features/pi/waveAnalytics.ts:80-83` · function · ×1 files · ×1 uses

```ts
export function roleSumCellText(role: AgentType, sum: RoleSum, column: WaveColumn): string
```

A role's sum under `column`: the role with its count, its figures, nothing under name, id and tier.

<a id="interface-sortedWaveRows"></a>

**`sortedWaveRows`** · `src/frontend/features/pi/waveAnalytics.ts:92-96` · function · ×1 files · ×1 uses

```ts
export function sortedWaveRows(rows: readonly WaveTableRow[], columns: readonly WaveColumn[], sort: WaveSort): WaveTableRow[]
```

Stable; unknown and absent values last in both directions; a sort by a column not in `columns` keeps the answer's order.

<a id="interface-waveCellText"></a>

**`waveCellText`** · `src/frontend/features/pi/waveAnalytics.ts:74-77` · function · ×1 files · ×1 uses

```ts
export function waveCellText(row: WaveTableRow, column: WaveColumn): string
```

<a id="interface-waveColumns"></a>

**`waveColumns`** · `src/frontend/features/pi/waveAnalytics.ts:58-61` · function · ×1 files · ×1 uses

```ts
export function waveColumns(rows: readonly WaveTableRow[]): WaveColumn[]
```

Identity, tokens by kind, tokens by each tool a row called (by name), cost.

<a id="interface-WaveColumn"></a>

**`WaveColumn`** · `src/frontend/features/pi/waveAnalytics.ts:20-22` · type · ×0 files · ×0 uses

```ts
export type WaveColumn
```
