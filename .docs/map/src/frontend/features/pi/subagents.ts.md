# `src/frontend/features/pi/subagents.ts`

The subagent roster's data: what the user's pi-subagents extension exposes over Pi RPC, folded into one row per child.

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/pi/types.ts`](types.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/AgentLine.tsx`](AgentLine.tsx.md)
- [`src/frontend/features/pi/BrainstormCards.tsx`](BrainstormCards.tsx.md)
- [`src/frontend/features/pi/FactoryCard.tsx`](FactoryCard.tsx.md)
- [`src/frontend/features/pi/InsightBlockers.tsx`](InsightBlockers.tsx.md)
- [`src/frontend/features/pi/InsightContext.tsx`](InsightContext.tsx.md)
- [`src/frontend/features/pi/InsightRuntime.tsx`](InsightRuntime.tsx.md)
- [`src/frontend/features/pi/InsightSpecifications.tsx`](InsightSpecifications.tsx.md)
- [`src/frontend/features/pi/InsightSwimlanes.tsx`](InsightSwimlanes.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/pi/PlanTree.tsx`](PlanTree.tsx.md)
- [`src/frontend/features/pi/SubagentMessages.tsx`](SubagentMessages.tsx.md)
- [`src/frontend/features/pi/SubagentRoster.tsx`](SubagentRoster.tsx.md)
- [`src/frontend/features/pi/WaveAnalytics.tsx`](WaveAnalytics.tsx.md)
- [`src/frontend/features/pi/agentsTable.ts`](agentsTable.ts.md)
- [`src/frontend/features/pi/factoryDetail.ts`](factoryDetail.ts.md)
- [`src/frontend/features/pi/liveSession.ts`](liveSession.ts.md)
- [`src/frontend/features/pi/waveAnalytics.ts`](waveAnalytics.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`formatCost`](#interface-formatCost) | function | ×10 | ×18 |  | `src/frontend/features/pi/subagents.ts:218-220` |
| [`formatDuration`](#interface-formatDuration) | function | ×9 | ×25 |  | `src/frontend/features/pi/subagents.ts:202-209` |
| [`formatTokens`](#interface-formatTokens) | function | ×7 | ×13 |  | `src/frontend/features/pi/subagents.ts:211-216` |
| [`SubagentRow`](#interface-SubagentRow) | interface | ×3 | ×9 |  | `src/frontend/features/pi/subagents.ts:24-41` |
| [`InspectReply`](#interface-InspectReply) | interface | ×2 | ×8 | `/subagents-inspect-rpc` reply, the parts the roster shows. | `src/frontend/features/pi/subagents.ts:44-50` |
| [`EMPTY_ROSTER`](#interface-EMPTY_ROSTER) | constant | ×1 | ×1 |  | `src/frontend/features/pi/subagents.ts:169` |
| [`INSPECT_WIDGET_KEY`](#interface-INSPECT_WIDGET_KEY) | constant | ×1 | ×1 |  | `src/frontend/features/pi/subagents.ts:16` |
| [`Roster`](#interface-Roster) | interface | ×1 | ×1 | Rows shown and the ids the user dismissed (or the next run cleared), which stay out. | `src/frontend/features/pi/subagents.ts:164-167` |
| [`SubagentStatus`](#interface-SubagentStatus) | type | ×1 | ×2 |  | `src/frontend/features/pi/subagents.ts:20` |
| [`currentRows`](#interface-currentRows) | function | ×1 | ×2 | The roster's rows for the current sources: background first, then foreground. | `src/frontend/features/pi/subagents.ts:159-161` |
| [`dismissFinished`](#interface-dismissFinished) | function | ×1 | ×2 | The finished rows go (dismissed, the user clears them or the next run starts). | `src/frontend/features/pi/subagents.ts:192-194` |
| [`dismissRows`](#interface-dismissRows) | function | ×1 | ×1 |  | `src/frontend/features/pi/subagents.ts:186-189` |
| [`elapsedMs`](#interface-elapsedMs) | function | ×1 | ×1 | Elapsed milliseconds of a row at `now`, if known. | `src/frontend/features/pi/subagents.ts:197-200` |
| [`inspectCommand`](#interface-inspectCommand) | function | ×1 | ×1 | The `/subagents-inspect-rpc` command line for `requestId` and a row's target. | `src/frontend/features/pi/subagents.ts:223-225` |
| [`isActive`](#interface-isActive) | constant | ×1 | ×2 |  | `src/frontend/features/pi/subagents.ts:22` |
| [`mergeRoster`](#interface-mergeRoster) | function | ×1 | ×2 | Fold the current rows into the roster: known rows update in place, new ones append, dismissed ones stay out. A row that… | `src/frontend/features/pi/subagents.ts:175-184` |
| [`parseInspectReply`](#interface-parseInspectReply) | function | ×1 | ×1 | The inspect reply a `subagent-inspect` widget carries, null for any other lines. | `src/frontend/features/pi/subagents.ts:228-233` |
| [`rowsFromToolDetails`](#interface-rowsFromToolDetails) | function | ×1 | ×1 | The foreground children of one `subagent` tool call, from its (partial or final) `details`. | `src/frontend/features/pi/subagents.ts:115-151` |
| [`str`](#interface-str) | constant | ×1 | ×5 |  | `src/frontend/features/pi/subagents.ts:54` |
| [`ASYNC_WIDGET_KEY`](#interface-ASYNC_WIDGET_KEY) | constant | ×0 | ×0 |  | `src/frontend/features/pi/subagents.ts:15` |
| [`rowsFromAsyncWidget`](#interface-rowsFromAsyncWidget) | function | ×0 | ×0 | The background children of the `subagent-async` widget's lines, in snapshot order. | `src/frontend/features/pi/subagents.ts:94-101` |
| [`rowsFromToolRuns`](#interface-rowsFromToolRuns) | function | ×0 | ×0 | Every foreground child of this connection's tool runs. | `src/frontend/features/pi/subagents.ts:154-156` |

<a id="interface-formatCost"></a>

**`formatCost`** · `src/frontend/features/pi/subagents.ts:218-220` · function · ×10 files · ×18 uses

```ts
export function formatCost(cost: MaybeKnown): string
```

<a id="interface-formatDuration"></a>

**`formatDuration`** · `src/frontend/features/pi/subagents.ts:202-209` · function · ×9 files · ×25 uses

```ts
export function formatDuration(ms: MaybeKnown): string
```

<a id="interface-formatTokens"></a>

**`formatTokens`** · `src/frontend/features/pi/subagents.ts:211-216` · function · ×7 files · ×13 uses

```ts
export function formatTokens(count: MaybeKnown): string
```

<a id="interface-SubagentRow"></a>

**`SubagentRow`** · `src/frontend/features/pi/subagents.ts:24-41` · interface · ×3 files · ×9 uses

```ts
export interface SubagentRow
```

<a id="interface-InspectReply"></a>

**`InspectReply`** · `src/frontend/features/pi/subagents.ts:44-50` · interface · ×2 files · ×8 uses

```ts
export interface InspectReply
```

`/subagents-inspect-rpc` reply, the parts the roster shows.

<a id="interface-EMPTY_ROSTER"></a>

**`EMPTY_ROSTER`** · `src/frontend/features/pi/subagents.ts:169` · constant · ×1 files · ×1 uses

```ts
export const EMPTY_ROSTER: Roster
```

<a id="interface-INSPECT_WIDGET_KEY"></a>

**`INSPECT_WIDGET_KEY`** · `src/frontend/features/pi/subagents.ts:16` · constant · ×1 files · ×1 uses

```ts
export const INSPECT_WIDGET_KEY
```

<a id="interface-Roster"></a>

**`Roster`** · `src/frontend/features/pi/subagents.ts:164-167` · interface · ×1 files · ×1 uses

```ts
export interface Roster
```

Rows shown and the ids the user dismissed (or the next run cleared), which stay out.

<a id="interface-SubagentStatus"></a>

**`SubagentStatus`** · `src/frontend/features/pi/subagents.ts:20` · type · ×1 files · ×2 uses

```ts
export type SubagentStatus
```

<a id="interface-currentRows"></a>

**`currentRows`** · `src/frontend/features/pi/subagents.ts:159-161` · function · ×1 files · ×2 uses

```ts
export function currentRows(runs: Record<string, ToolRun>, widgets: Record<string, string[]>): SubagentRow[]
```

The roster's rows for the current sources: background first, then foreground.

<a id="interface-dismissFinished"></a>

**`dismissFinished`** · `src/frontend/features/pi/subagents.ts:192-194` · function · ×1 files · ×2 uses

```ts
export function dismissFinished(roster: Roster): Roster
```

The finished rows go (dismissed, the user clears them or the next run starts).

<a id="interface-dismissRows"></a>

**`dismissRows`** · `src/frontend/features/pi/subagents.ts:186-189` · function · ×1 files · ×1 uses

```ts
export function dismissRows(roster: Roster, ids: readonly string[]): Roster
```

<a id="interface-elapsedMs"></a>

**`elapsedMs`** · `src/frontend/features/pi/subagents.ts:197-200` · function · ×1 files · ×1 uses

```ts
export function elapsedMs(row: SubagentRow, now: number): number | undefined
```

Elapsed milliseconds of a row at `now`, if known.

<a id="interface-inspectCommand"></a>

**`inspectCommand`** · `src/frontend/features/pi/subagents.ts:223-225` · function · ×1 files · ×1 uses

```ts
export function inspectCommand(requestId: string, target: NonNullable<SubagentRow["inspect"]>): string
```

The `/subagents-inspect-rpc` command line for `requestId` and a row's target.

<a id="interface-isActive"></a>

**`isActive`** · `src/frontend/features/pi/subagents.ts:22` · constant · ×1 files · ×2 uses

```ts
export const isActive
```

<a id="interface-mergeRoster"></a>

**`mergeRoster`** · `src/frontend/features/pi/subagents.ts:175-184` · function · ×1 files · ×2 uses

```ts
export function mergeRoster(roster: Roster, current: readonly SubagentRow[], now = Date.now()): Roster
```

Fold the current rows into the roster: known rows update in place, new ones append, dismissed ones stay out.
A row that was active and is gone from the sources (its widget retracted) finished, its end is unknown.

<a id="interface-parseInspectReply"></a>

**`parseInspectReply`** · `src/frontend/features/pi/subagents.ts:228-233` · function · ×1 files · ×1 uses

```ts
export function parseInspectReply(lines: readonly string[] | undefined): InspectReply | null
```

The inspect reply a `subagent-inspect` widget carries, null for any other lines.

<a id="interface-rowsFromToolDetails"></a>

**`rowsFromToolDetails`** · `src/frontend/features/pi/subagents.ts:115-151` · function · ×1 files · ×1 uses

```ts
export function rowsFromToolDetails(toolCallId: string, details: unknown, running: boolean): SubagentRow[]
```

The foreground children of one `subagent` tool call, from its (partial or final) `details`.

<a id="interface-str"></a>

**`str`** · `src/frontend/features/pi/subagents.ts:54` · constant · ×1 files · ×5 uses

```ts
export const str
```

<a id="interface-ASYNC_WIDGET_KEY"></a>

**`ASYNC_WIDGET_KEY`** · `src/frontend/features/pi/subagents.ts:15` · constant · ×0 files · ×0 uses

```ts
export const ASYNC_WIDGET_KEY
```

<a id="interface-rowsFromAsyncWidget"></a>

**`rowsFromAsyncWidget`** · `src/frontend/features/pi/subagents.ts:94-101` · function · ×0 files · ×0 uses

```ts
export function rowsFromAsyncWidget(lines: readonly string[] | undefined): SubagentRow[]
```

The background children of the `subagent-async` widget's lines, in snapshot order.

<a id="interface-rowsFromToolRuns"></a>

**`rowsFromToolRuns`** · `src/frontend/features/pi/subagents.ts:154-156` · function · ×0 files · ×0 uses

```ts
export function rowsFromToolRuns(runs: Record<string, ToolRun>): SubagentRow[]
```

Every foreground child of this connection's tool runs.
