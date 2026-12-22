# `src/frontend/features/pi/agentsTable.ts`

Model of the old agents table (columns, cell text, sort, hidden/ordered stored view); only SortDirection is still used.

No UI renders this table any more (WaveAnalytics has its own WaveAgentsTable). Production imports only the SortDirection type from here (sortedByValue.ts, waveAnalytics.ts); everything else is referenced by agentsTable.test.ts alone.

Consumes:
- DEVICE_SETTINGS.agentsTable key
- FactoryAgentRow and formatDuration from lib/domain/factory
- formatCost from ./subagents
- sortedByValue

Provides:
- SortDirection (the only production use)
- AGENT_COLUMNS, parseAgentsTableView, sortedBy, hiddenToggled, moved, sortedRows, cellText (test-only)

Facts:
- The localStorage key gigachad:agents-table is registered in lib/settings/deviceSettings.ts but nothing reads it

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/sortedByValue.ts`](sortedByValue.ts.md)
- [`src/frontend/features/pi/subagents.ts`](subagents.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/settings/deviceSettings.ts`](../../lib/settings/deviceSettings.ts.md)

## Imported by

- [`src/frontend/features/pi/sortedByValue.ts`](sortedByValue.ts.md)
- [`src/frontend/features/pi/waveAnalytics.ts`](waveAnalytics.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`SortDirection`](#interface-SortDirection) | type | ×2 | ×2 |  | `src/frontend/features/pi/agentsTable.ts:26` |
| [`AGENTS_TABLE_STORAGE_KEY`](#interface-AGENTS_TABLE_STORAGE_KEY) | constant | ×0 | ×0 |  | `src/frontend/features/pi/agentsTable.ts:36` |
| [`AGENT_COLUMNS`](#interface-AGENT_COLUMNS) | constant | ×0 | ×0 |  | `src/frontend/features/pi/agentsTable.ts:11` |
| [`AGENT_COLUMN_LABELS`](#interface-AGENT_COLUMN_LABELS) | constant | ×0 | ×0 |  | `src/frontend/features/pi/agentsTable.ts:14-24` |
| [`AgentColumn`](#interface-AgentColumn) | type | ×0 | ×0 |  | `src/frontend/features/pi/agentsTable.ts:12` |
| [`AgentsTableView`](#interface-AgentsTableView) | interface | ×0 | ×0 |  | `src/frontend/features/pi/agentsTable.ts:28-34` |
| [`cellText`](#interface-cellText) | function | ×0 | ×0 |  | `src/frontend/features/pi/agentsTable.ts:106-117` |
| [`hiddenToggled`](#interface-hiddenToggled) | function | ×0 | ×0 |  | `src/frontend/features/pi/agentsTable.ts:69-72` |
| [`moved`](#interface-moved) | function | ×0 | ×0 | `column` takes the place of `before` in `order`; the others keep their relative order. | `src/frontend/features/pi/agentsTable.ts:75-81` |
| [`parseAgentsTableView`](#interface-parseAgentsTableView) | function | ×0 | ×0 | A stored value made valid: unknown or repeated ids dropped, missing columns appended in default order, a bad sort null. | `src/frontend/features/pi/agentsTable.ts:55-61` |
| [`sortedBy`](#interface-sortedBy) | function | ×0 | ×0 | Another column or none -> asc; same column asc -> desc; desc -> asc. | `src/frontend/features/pi/agentsTable.ts:64-67` |
| [`sortedRows`](#interface-sortedRows) | function | ×0 | ×0 | Stable; null values last in both directions. | `src/frontend/features/pi/agentsTable.ts:90-93` |

<a id="interface-SortDirection"></a>

**`SortDirection`** · `src/frontend/features/pi/agentsTable.ts:26` · type · ×2 files · ×2 uses

```ts
export type SortDirection
```

<a id="interface-AGENTS_TABLE_STORAGE_KEY"></a>

**`AGENTS_TABLE_STORAGE_KEY`** · `src/frontend/features/pi/agentsTable.ts:36` · constant · ×0 files · ×0 uses

```ts
export const AGENTS_TABLE_STORAGE_KEY
```

<a id="interface-AGENT_COLUMNS"></a>

**`AGENT_COLUMNS`** · `src/frontend/features/pi/agentsTable.ts:11` · constant · ×0 files · ×0 uses

```ts
export const AGENT_COLUMNS
```

<a id="interface-AGENT_COLUMN_LABELS"></a>

**`AGENT_COLUMN_LABELS`** · `src/frontend/features/pi/agentsTable.ts:14-24` · constant · ×0 files · ×0 uses

```ts
export const AGENT_COLUMN_LABELS: Record<AgentColumn, string>
```

<a id="interface-AgentColumn"></a>

**`AgentColumn`** · `src/frontend/features/pi/agentsTable.ts:12` · type · ×0 files · ×0 uses

```ts
export type AgentColumn
```

<a id="interface-AgentsTableView"></a>

**`AgentsTableView`** · `src/frontend/features/pi/agentsTable.ts:28-34` · interface · ×0 files · ×0 uses

```ts
export interface AgentsTableView
```

<a id="interface-cellText"></a>

**`cellText`** · `src/frontend/features/pi/agentsTable.ts:106-117` · function · ×0 files · ×0 uses

```ts
export function cellText(row: FactoryAgentRow, column: AgentColumn): string
```

<a id="interface-hiddenToggled"></a>

**`hiddenToggled`** · `src/frontend/features/pi/agentsTable.ts:69-72` · function · ×0 files · ×0 uses

```ts
export function hiddenToggled(view: AgentsTableView, column: AgentColumn): AgentsTableView
```

<a id="interface-moved"></a>

**`moved`** · `src/frontend/features/pi/agentsTable.ts:75-81` · function · ×0 files · ×0 uses

```ts
export function moved(view: AgentsTableView, column: AgentColumn, before: AgentColumn): AgentsTableView
```

`column` takes the place of `before` in `order`; the others keep their relative order.

<a id="interface-parseAgentsTableView"></a>

**`parseAgentsTableView`** · `src/frontend/features/pi/agentsTable.ts:55-61` · function · ×0 files · ×0 uses

```ts
export function parseAgentsTableView(raw: unknown): AgentsTableView
```

A stored value made valid: unknown or repeated ids dropped, missing columns appended in default order, a bad sort null.

<a id="interface-sortedBy"></a>

**`sortedBy`** · `src/frontend/features/pi/agentsTable.ts:64-67` · function · ×0 files · ×0 uses

```ts
export function sortedBy(view: AgentsTableView, column: AgentColumn): AgentsTableView
```

Another column or none -> asc; same column asc -> desc; desc -> asc.

<a id="interface-sortedRows"></a>

**`sortedRows`** · `src/frontend/features/pi/agentsTable.ts:90-93` · function · ×0 files · ×0 uses

```ts
export function sortedRows(rows: readonly FactoryAgentRow[], sort: AgentsTableView["sort"]): FactoryAgentRow[]
```

Stable; null values last in both directions.
