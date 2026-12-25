# `src/frontend/features/pi/subagents.ts`

Turns a thread's items into the list of subagents it started, with their status, cost, times and details.

An agent can start child agents in three ways: in the background, in the foreground of a tool call, or as a child of its harness (the agent program that runs it). Each leaves different traces in transcripts of earlier engines; the Pi engine makes no widget or `subagent` items and passes a tool result on as text, without its `details` JSON. This file reads all three into one kind of row for the subagent roster. It also builds and reads the request for a background child's details, and formats durations, tokens and costs for other factory tables.

Consumes:
- Items `widget/subagent-async` and `widget/subagent-inspect` of the pi-subagents extension: one line with a fixed prefix followed by JSON
- The `details` of `subagent` tool results, sent as Pi's result JSON `{content, details}`
- Harness items of kind `subagent`

Provides:
- One row per child: background ones first, then foreground, then harness children
- The roster fold: known rows update in place, new ones append, dismissed ones stay out
- The arguments of `/subagents-inspect-rpc` and the matching of its reply by request id
- Duration, token and cost texts that show the unknown mark for a missing number

Invariants:
- Row ids must stay stable between reads (`async:…`, `fg:…`, a harness child's thread id or else its item id): updating and dismissing go by id
- Extension data is read leniently: a missing or unknown field does not throw

Facts:
- Background children carry no tokens or cost; harness children carry only label and status
- A harness child counts as running while a turn runs and no user message, a steer included, follows its item, and as done otherwise; its item's own status is not read
- A row that was active and disappears from its source is shown as done, with the time it was noticed as its end
- Only leaves of a background run become rows; host monitor steps are skipped
- An unknown background state is shown as running
- From thread items, a foreground call's children appear only once its result arrived: a call without one has no details to read
- Of a harness child's messages only the latest 20 are shown, with tool arguments cut to 200 characters

## Directory

- [`src/frontend/features/pi/`](../pi.md)

## Imports

- [`src/frontend/features/conversation/tools/format.ts`](../conversation/tools/format.ts.md)
- [`src/frontend/lib/client/index.ts`](../../lib/client/index.ts.md)
- [`src/frontend/lib/domain/factory.ts`](../../lib/domain/factory.ts.md)
- [`src/frontend/lib/domain/threads.ts`](../../lib/domain/threads.ts.md)
- [`src/frontend/lib/utils.ts`](../../lib/utils.ts.md)

## Imported by

- [`src/frontend/features/pi/AgentLine.tsx`](AgentLine.tsx.md)
- [`src/frontend/features/pi/BrainstormCards.tsx`](BrainstormCards.tsx.md)
- [`src/frontend/features/pi/FactoryCard.tsx`](FactoryCard.tsx.md)
- [`src/frontend/features/pi/InsightBlockers.tsx`](InsightBlockers.tsx.md)
- [`src/frontend/features/pi/InsightContext.tsx`](InsightContext.tsx.md)
- [`src/frontend/features/pi/InsightRuntime.tsx`](InsightRuntime.tsx.md)
- [`src/frontend/features/pi/InsightSpecifications.tsx`](InsightSpecifications.tsx.md)
- [`src/frontend/features/pi/InsightSummary.tsx`](InsightSummary.tsx.md)
- [`src/frontend/features/pi/InsightSwimlanes.tsx`](InsightSwimlanes.tsx.md)
- [`src/frontend/features/pi/PiTab.tsx`](PiTab.tsx.md)
- [`src/frontend/features/pi/PlanTree.tsx`](PlanTree.tsx.md)
- [`src/frontend/features/pi/SubagentMessages.tsx`](SubagentMessages.tsx.md)
- [`src/frontend/features/pi/SubagentRoster.tsx`](SubagentRoster.tsx.md)
- [`src/frontend/features/pi/WaveAnalytics.tsx`](WaveAnalytics.tsx.md)
- [`src/frontend/features/pi/factoryDetail.ts`](factoryDetail.ts.md)
- [`src/frontend/features/pi/useThreadRoster.tsx`](useThreadRoster.tsx.md)
- [`src/frontend/features/pi/useThreadSubagents.ts`](useThreadSubagents.ts.md)
- [`src/frontend/features/pi/waveAnalytics.ts`](waveAnalytics.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`formatCost`](#interface-formatCost) | function | ×10 | ×18 |  | `src/frontend/features/pi/subagents.ts:259-261` |
| [`formatDuration`](#interface-formatDuration) | function | ×10 | ×25 | Whole seconds below a minute, from there on as the tool rows write it. | `src/frontend/features/pi/subagents.ts:245-250` |
| [`formatTokens`](#interface-formatTokens) | function | ×7 | ×12 |  | `src/frontend/features/pi/subagents.ts:252-257` |
| [`SubagentRow`](#interface-SubagentRow) | interface | ×4 | ×15 |  | `src/frontend/features/pi/subagents.ts:26-43` |
| [`InspectReply`](#interface-InspectReply) | interface | ×2 | ×9 | `/subagents-inspect-rpc` reply, the parts the roster shows. | `src/frontend/features/pi/subagents.ts:46-52` |
| [`EMPTY_ROSTER`](#interface-EMPTY_ROSTER) | constant | ×1 | ×1 |  | `src/frontend/features/pi/subagents.ts:211` |
| [`INSPECT_COMMAND`](#interface-INSPECT_COMMAND) | constant | ×1 | ×1 |  | `src/frontend/features/pi/subagents.ts:263` |
| [`Roster`](#interface-Roster) | interface | ×1 | ×1 | Rows shown and the ids the user dismissed (or the next run cleared), which stay out. | `src/frontend/features/pi/subagents.ts:206-209` |
| [`SubagentStatus`](#interface-SubagentStatus) | type | ×1 | ×2 |  | `src/frontend/features/pi/subagents.ts:22` |
| [`dismissFinished`](#interface-dismissFinished) | function | ×1 | ×2 | The finished rows go (dismissed, the user clears them or the next run starts). | `src/frontend/features/pi/subagents.ts:234-236` |
| [`dismissRows`](#interface-dismissRows) | function | ×1 | ×1 |  | `src/frontend/features/pi/subagents.ts:228-231` |
| [`elapsedMs`](#interface-elapsedMs) | function | ×1 | ×1 | Elapsed milliseconds of a row at `now`, if known. | `src/frontend/features/pi/subagents.ts:239-242` |
| [`inspectCommandArgs`](#interface-inspectCommandArgs) | function | ×1 | ×1 | The arguments of `/subagents-inspect-rpc` for `requestId` and a row's target. | `src/frontend/features/pi/subagents.ts:266-268` |
| [`inspectReplyFromThreadItems`](#interface-inspectReplyFromThreadItems) | function | ×1 | ×1 | A harness child's task (its first user message) and latest messages, read from its own thread's items. | `src/frontend/features/pi/subagents.ts:301-307` |
| [`inspectReplyInItems`](#interface-inspectReplyInItems) | function | ×1 | ×1 | The inspect reply for `requestId` among a thread's `widget/subagent-inspect` items, null until it arrived. | `src/frontend/features/pi/subagents.ts:273-280` |
| [`isActive`](#interface-isActive) | constant | ×1 | ×2 |  | `src/frontend/features/pi/subagents.ts:24` |
| [`mergeRoster`](#interface-mergeRoster) | function | ×1 | ×2 | Fold the current rows into the roster: known rows update in place, new ones append, dismissed ones stay out. A row that… | `src/frontend/features/pi/subagents.ts:217-226` |
| [`rowsFromThreadItems`](#interface-rowsFromThreadItems) | function | ×1 | ×1 | The roster's rows for a thread's transcript: background children of the latest `widget/subagent-async` item, foreground… | `src/frontend/features/pi/subagents.ts:187-203` |
| [`str`](#interface-str) | constant | ×1 | ×5 |  | `src/frontend/features/pi/subagents.ts:56` |
| [`parseInspectReply`](#interface-parseInspectReply) | function | ×0 | ×0 | The inspect reply a `subagent-inspect` widget carries, null for any other lines. | `src/frontend/features/pi/subagents.ts:310-315` |
| [`rowsFromAsyncWidget`](#interface-rowsFromAsyncWidget) | function | ×0 | ×0 | The background children of the `subagent-async` widget's lines, in snapshot order. | `src/frontend/features/pi/subagents.ts:96-103` |
| [`rowsFromToolDetails`](#interface-rowsFromToolDetails) | function | ×0 | ×0 | The foreground children of one `subagent` tool call, from its (partial or final) `details`. | `src/frontend/features/pi/subagents.ts:117-153` |

<a id="interface-formatCost"></a>

**`formatCost`** · `src/frontend/features/pi/subagents.ts:259-261` · function · ×10 files · ×18 uses

```ts
export function formatCost(cost: MaybeKnown): string
```

<a id="interface-formatDuration"></a>

**`formatDuration`** · `src/frontend/features/pi/subagents.ts:245-250` · function · ×10 files · ×25 uses

```ts
export function formatDuration(ms: MaybeKnown): string
```

Whole seconds below a minute, from there on as the tool rows write it.

<a id="interface-formatTokens"></a>

**`formatTokens`** · `src/frontend/features/pi/subagents.ts:252-257` · function · ×7 files · ×12 uses

```ts
export function formatTokens(count: MaybeKnown): string
```

<a id="interface-SubagentRow"></a>

**`SubagentRow`** · `src/frontend/features/pi/subagents.ts:26-43` · interface · ×4 files · ×15 uses

```ts
export interface SubagentRow
```

<a id="interface-InspectReply"></a>

**`InspectReply`** · `src/frontend/features/pi/subagents.ts:46-52` · interface · ×2 files · ×9 uses

```ts
export interface InspectReply
```

`/subagents-inspect-rpc` reply, the parts the roster shows.

<a id="interface-EMPTY_ROSTER"></a>

**`EMPTY_ROSTER`** · `src/frontend/features/pi/subagents.ts:211` · constant · ×1 files · ×1 uses

```ts
export const EMPTY_ROSTER: Roster
```

<a id="interface-INSPECT_COMMAND"></a>

**`INSPECT_COMMAND`** · `src/frontend/features/pi/subagents.ts:263` · constant · ×1 files · ×1 uses

```ts
export const INSPECT_COMMAND
```

<a id="interface-Roster"></a>

**`Roster`** · `src/frontend/features/pi/subagents.ts:206-209` · interface · ×1 files · ×1 uses

```ts
export interface Roster
```

Rows shown and the ids the user dismissed (or the next run cleared), which stay out.

<a id="interface-SubagentStatus"></a>

**`SubagentStatus`** · `src/frontend/features/pi/subagents.ts:22` · type · ×1 files · ×2 uses

```ts
export type SubagentStatus
```

<a id="interface-dismissFinished"></a>

**`dismissFinished`** · `src/frontend/features/pi/subagents.ts:234-236` · function · ×1 files · ×2 uses

```ts
export function dismissFinished(roster: Roster): Roster
```

The finished rows go (dismissed, the user clears them or the next run starts).

<a id="interface-dismissRows"></a>

**`dismissRows`** · `src/frontend/features/pi/subagents.ts:228-231` · function · ×1 files · ×1 uses

```ts
export function dismissRows(roster: Roster, ids: readonly string[]): Roster
```

<a id="interface-elapsedMs"></a>

**`elapsedMs`** · `src/frontend/features/pi/subagents.ts:239-242` · function · ×1 files · ×1 uses

```ts
export function elapsedMs(row: SubagentRow, now: number): number | undefined
```

Elapsed milliseconds of a row at `now`, if known.

<a id="interface-inspectCommandArgs"></a>

**`inspectCommandArgs`** · `src/frontend/features/pi/subagents.ts:266-268` · function · ×1 files · ×1 uses

```ts
export function inspectCommandArgs(requestId: string, target: NonNullable<SubagentRow["inspect"]>): string
```

The arguments of `/subagents-inspect-rpc` for `requestId` and a row's target.

<a id="interface-inspectReplyFromThreadItems"></a>

**`inspectReplyFromThreadItems`** · `src/frontend/features/pi/subagents.ts:301-307` · function · ×1 files · ×1 uses

```ts
export function inspectReplyFromThreadItems(childThreadId: string, items: readonly ThreadItem[]): InspectReply
```

A harness child's task (its first user message) and latest messages, read from its own thread's items.

<a id="interface-inspectReplyInItems"></a>

**`inspectReplyInItems`** · `src/frontend/features/pi/subagents.ts:273-280` · function · ×1 files · ×1 uses

```ts
export function inspectReplyInItems(items: readonly ThreadItem[], requestId: string): InspectReply | null
```

The inspect reply for `requestId` among a thread's `widget/subagent-inspect` items, null until it arrived.

<a id="interface-isActive"></a>

**`isActive`** · `src/frontend/features/pi/subagents.ts:24` · constant · ×1 files · ×2 uses

```ts
export const isActive
```

<a id="interface-mergeRoster"></a>

**`mergeRoster`** · `src/frontend/features/pi/subagents.ts:217-226` · function · ×1 files · ×2 uses

```ts
export function mergeRoster(roster: Roster, current: readonly SubagentRow[], now = Date.now()): Roster
```

Fold the current rows into the roster: known rows update in place, new ones append, dismissed ones stay out.
A row that was active and is gone from the sources (its widget retracted) finished, its end is unknown.

<a id="interface-rowsFromThreadItems"></a>

**`rowsFromThreadItems`** · `src/frontend/features/pi/subagents.ts:187-203` · function · ×1 files · ×1 uses

```ts
export function rowsFromThreadItems(transcript: RowsSource): SubagentRow[]
```

The roster's rows for a thread's transcript: background children of the latest `widget/subagent-async` item, foreground
children of `subagent` tool calls (running until their result arrives), then one row per harness `subagent` item.

<a id="interface-str"></a>

**`str`** · `src/frontend/features/pi/subagents.ts:56` · constant · ×1 files · ×5 uses

```ts
export const str
```

<a id="interface-parseInspectReply"></a>

**`parseInspectReply`** · `src/frontend/features/pi/subagents.ts:310-315` · function · ×0 files · ×0 uses

```ts
export function parseInspectReply(lines: readonly string[] | undefined): InspectReply | null
```

The inspect reply a `subagent-inspect` widget carries, null for any other lines.

<a id="interface-rowsFromAsyncWidget"></a>

**`rowsFromAsyncWidget`** · `src/frontend/features/pi/subagents.ts:96-103` · function · ×0 files · ×0 uses

```ts
export function rowsFromAsyncWidget(lines: readonly string[] | undefined): SubagentRow[]
```

The background children of the `subagent-async` widget's lines, in snapshot order.

<a id="interface-rowsFromToolDetails"></a>

**`rowsFromToolDetails`** · `src/frontend/features/pi/subagents.ts:117-153` · function · ×0 files · ×0 uses

```ts
export function rowsFromToolDetails(toolCallId: string, details: unknown, running: boolean): SubagentRow[]
```

The foreground children of one `subagent` tool call, from its (partial or final) `details`.
