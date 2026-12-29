# `src/frontend/features/factory/panel/waveAnalytics.ts`

Defines the columns, cell texts and sort values of the table of what each agent of a factory wave used and cost

A wave is a batch of tasks the agent factory runs together. The table lists its agents with their tokens by kind and by tool, and their cost; this file is its logic without any React.

Consumes:
- The rows and per-role sums of the factory's `waves.table` answer
- The analytics tables' shared row sort, which also owns what a press on a column does to the sort

Provides:
- Columns for identity, tokens by kind, one pair per tool any row called, and cost
- The rows sorted by a chosen column

Invariants:
- Figures are shown as the factory gave them: nothing is summed or derived here
- In the token and cost columns null means unknown and shows the unknown mark, undefined means the agent never called the tool and shows an empty cell; a row without a tier shows an empty cell too

Facts:
- Tool columns depend on the rows, so a sort can name a column that is gone: the answer's order is kept then
- Tiers sort by rank, not by name

## Directory

- [`src/frontend/features/factory/panel/`](../panel.md)

## Imports

- [`src/frontend/features/factory/panel/sortableTable.tsx`](sortableTable.tsx.md)
- [`src/frontend/lib/domain/factory.ts`](../../../lib/domain/factory.ts.md)
- [`src/frontend/lib/factory-answers/answers.ts`](../../../lib/factory-answers/answers.ts.md)

## Imported by

- [`src/frontend/features/factory/panel/WaveAnalytics.tsx`](WaveAnalytics.tsx.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`roleSumCellText`](#interface-roleSumCellText) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/waveAnalytics.ts:68-71` |
| [`sortedWaveRows`](#interface-sortedWaveRows) | function | ×1 | ×1 | Unknown and absent values sort last in both directions. | `src/frontend/features/factory/panel/waveAnalytics.ts:74-76` |
| [`waveCellText`](#interface-waveCellText) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/waveAnalytics.ts:63-66` |
| [`waveColumns`](#interface-waveColumns) | function | ×1 | ×1 |  | `src/frontend/features/factory/panel/waveAnalytics.ts:48-51` |
| [`WaveColumn`](#interface-WaveColumn) | type | ×0 | ×0 |  | `src/frontend/features/factory/panel/waveAnalytics.ts:13-15` |

<a id="interface-roleSumCellText"></a>

**`roleSumCellText`** · `src/frontend/features/factory/panel/waveAnalytics.ts:68-71` · function · ×1 files · ×1 uses

```ts
export function roleSumCellText(role: AgentType, sum: RoleSum, column: WaveColumn): string
```

<a id="interface-sortedWaveRows"></a>

**`sortedWaveRows`** · `src/frontend/features/factory/panel/waveAnalytics.ts:74-76` · function · ×1 files · ×1 uses

```ts
export function sortedWaveRows(rows: readonly WaveTableRow[], columns: readonly WaveColumn[], sort: Sort): WaveTableRow[]
```

Unknown and absent values sort last in both directions.

<a id="interface-waveCellText"></a>

**`waveCellText`** · `src/frontend/features/factory/panel/waveAnalytics.ts:63-66` · function · ×1 files · ×1 uses

```ts
export function waveCellText(row: WaveTableRow, column: WaveColumn): string
```

<a id="interface-waveColumns"></a>

**`waveColumns`** · `src/frontend/features/factory/panel/waveAnalytics.ts:48-51` · function · ×1 files · ×1 uses

```ts
export function waveColumns(rows: readonly WaveTableRow[]): WaveColumn[]
```

<a id="interface-WaveColumn"></a>

**`WaveColumn`** · `src/frontend/features/factory/panel/waveAnalytics.ts:13-15` · type · ×0 files · ×0 uses

```ts
export type WaveColumn
```
