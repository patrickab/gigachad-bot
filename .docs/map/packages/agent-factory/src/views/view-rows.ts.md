# `packages/agent-factory/src/views/view-rows.ts`

Turns the factory's state into the Pi panel's work tree (now, plans, history) and the agents table.

The Pi panel draws the work tree and the agents table from this one view model; the wave listing answers the table, the session's cost and what is unknown from it, so both agree about what runs and what it cost. It yields nested rows with raw numbers, each with whether it is open by default; formatting, widths and what the user opens or closes are left to the surface.

Consumes:
- The assembled tree input: looks of waves, kept records of ended waves, plans with identities, agents outside waves, open workspaces, brainstorm
- The metrics rules for cost, done tasks and per-task averages
- Whether a wave is stuck or needs the supervisor, as its view states it: the tree does not decide this itself

Provides:
- The factory tree with its header numbers and the list of what is unknown, and the types of its rows
- The agents table: every agent of the looked waves and, of the plans' agents and those outside waves, the ones active or started in one time window, with their sums and the session's totals
- The session's cost and what its numbers could not know, without building a tree
- The types that state which fields of a looked and of an ended wave the tree reads

Invariants:
- No I/O; the current time is passed in
- Header cost and table totals are computed from the same session runs, so they agree
- Row ids start with their group, because one wave can stand both in `now` and under its plan
- Every plan store in the input must have an identity; a missing one throws
- A brainstorm look is never changed in place: its row is kept per look object, so a change would not show
- A wave field the tree newly reads is added to the wave's input type first; the input's assembly then fails to compile until it sends the field, unless the field is optional

State:
- The brainstorm's row per look object, in a module-level WeakMap: gone with the look

Facts:
- A building wave whose tasks can never start while another still works is not stuck: its row shows the stage and names those tasks among its facts
- The brainstorm's row holds a row per path to each record, so it can be far larger than the record count; it is built once per look because it does not depend on the current time
- A row's `context` holds the agent's output tokens over all its calls, not its context size; the agents table's own rows carry the real context
- Running coders, documenters, scouts and architects have their time advanced from the read to `now`, so a surface can redraw without reading again
- A plan is one brainstorm plan over all its stores; it is open while a wave is not final, an agent works, or no wave was declared
- A finished task outside a wave is sorted in history by its start, not its end
- Rows that need the supervisor come first in `now` and, after the brainstorm's row, in `plans`
- Workspace cost shows on its row only and is not in the header's cost
- A plan's specification count leaves cancelled waves out; delivered means served by a merged wave

## Directory

- [`packages/agent-factory/src/views/`](../views.md)

## Imports

- [`packages/agent-factory/src/agents/map-use.ts`](../agents/map-use.ts.md)
- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/brainstorm-graph.ts`](../plan/brainstorm-graph.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)
- [`packages/agent-factory/src/views/agent-view.ts`](agent-view.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](cards.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/notifier.ts`](../actions/notifier.ts.md)
- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/pi/supervisor-session.ts`](../pi/supervisor-session.ts.md)
- [`packages/agent-factory/src/pi/task-detail-tui.ts`](../pi/task-detail-tui.ts.md)
- [`packages/agent-factory/src/views/session-widget.ts`](session-widget.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](tree-input.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](view-fixtures.ts.md)
- [`packages/agent-factory/src/views/wave-answers.ts`](wave-answers.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TreeInput`](#interface-TreeInput) | type | ×6 | ×15 | What `factoryTree` and `agentTable` are built from: state files only. `ended`: the folds of the session's ended waves… | `packages/agent-factory/src/views/view-rows.ts:556-568` |
| [`LISTED_WINDOW`](#interface-LISTED_WINDOW) | constant | ×3 | ×3 | The agents window of a listing without `all`: its waves' window. | `packages/agent-factory/src/views/view-rows.ts:113` |
| [`TreeWave`](#interface-TreeWave) | type | ×3 | ×4 | A wave for the tree: its view with its agents and runs and when it began and ended. | `packages/agent-factory/src/views/view-rows.ts:103` |
| [`FactoryTree`](#interface-FactoryTree) | interface | ×2 | ×2 |  | `packages/agent-factory/src/views/view-rows.ts:82-89` |
| [`TreeRow`](#interface-TreeRow) | interface | ×2 | ×8 |  | `packages/agent-factory/src/views/view-rows.ts:40-73` |
| [`agentTable`](#interface-agentTable) | function | ×2 | ×2 | The agents of `input.window`: every agent of the listed waves, and each plan agent and agent outside a wave that is… | `packages/agent-factory/src/views/view-rows.ts:655-663` |
| [`sessionUnknown`](#interface-sessionUnknown) | function | ×2 | ×2 | What the numbers over `input` could not know: the agents of unknown usage, then what the input names itself. | `packages/agent-factory/src/views/view-rows.ts:602-605` |
| [`PlanIdentity`](#interface-PlanIdentity) | type | ×1 | ×2 | A brainstorm plan (contract waves-list-answer, tree): `key` `&lt;basename of the brainstorm repo>/&lt;plan_name>`, `name` its… | `packages/agent-factory/src/views/view-rows.ts:548` |
| [`RunsInput`](#interface-RunsInput) | type | ×1 | ×1 | What the agents table and the session's cost are built from. | `packages/agent-factory/src/views/view-rows.ts:571` |
| [`TreeFold`](#interface-TreeFold) | type | ×1 | ×1 | An ended wave outside the listing for the tree: the fields of its fold and kept record its row and the totals read. | `packages/agent-factory/src/views/view-rows.ts:106-110` |
| [`factoryTree`](#interface-factoryTree) | function | ×1 | ×1 | `now`: ISO time, the end of everything still open. | `packages/agent-factory/src/views/view-rows.ts:612-649` |
| [`sessionCost`](#interface-sessionCost) | function | ×1 | ×1 | The cost of the session's runs in dollars, null while unknown: the tree's `header.cost`. | `packages/agent-factory/src/views/view-rows.ts:597-599` |

<a id="interface-TreeInput"></a>

**`TreeInput`** · `packages/agent-factory/src/views/view-rows.ts:556-568` · type · ×6 files · ×15 uses

```ts
export type TreeInput
```

What `factoryTree` and `agentTable` are built from: state files only. `ended`: the folds of the session's ended waves
left out of `waves`; `unknown`: those of them whose record could not be read or computed; `maps`, `planIdentities`:
by plan store, every store of `waves`, `ended` and `plans` has its identity; `others`: the agents outside the waves and plans (`sessionAgents`);
`workspaces`: the open workspaces of the listing; `window`: which agents the table's rows are; `at`: ISO, when it was read.

<a id="interface-LISTED_WINDOW"></a>

**`LISTED_WINDOW`** · `packages/agent-factory/src/views/view-rows.ts:113` · constant · ×3 files · ×3 uses

```ts
export const LISTED_WINDOW: Window
```

The agents window of a listing without `all`: its waves' window.

<a id="interface-TreeWave"></a>

**`TreeWave`** · `packages/agent-factory/src/views/view-rows.ts:103` · type · ×3 files · ×4 uses

```ts
export type TreeWave
```

A wave for the tree: its view with its agents and runs and when it began and ended.

<a id="interface-FactoryTree"></a>

**`FactoryTree`** · `packages/agent-factory/src/views/view-rows.ts:82-89` · interface · ×2 files · ×2 uses

```ts
export interface FactoryTree
```

<a id="interface-TreeRow"></a>

**`TreeRow`** · `packages/agent-factory/src/views/view-rows.ts:40-73` · interface · ×2 files · ×8 uses

```ts
export interface TreeRow
```

<a id="interface-agentTable"></a>

**`agentTable`** · `packages/agent-factory/src/views/view-rows.ts:655-663` · function · ×2 files · ×2 uses

```ts
export function agentTable(read: RunsInput, now: string): AgentTable
```

The agents of `input.window`: every agent of the listed waves, and each plan agent and agent outside a wave that is
active or started within the window before `now` (all of them for window `all`). `now`: ISO time.

<a id="interface-sessionUnknown"></a>

**`sessionUnknown`** · `packages/agent-factory/src/views/view-rows.ts:602-605` · function · ×2 files · ×2 uses

```ts
export function sessionUnknown(input: RunsInput & Pick<TreeInput, "unknown">): Unknown[]
```

What the numbers over `input` could not know: the agents of unknown usage, then what the input names itself.

<a id="interface-PlanIdentity"></a>

**`PlanIdentity`** · `packages/agent-factory/src/views/view-rows.ts:548` · type · ×1 files · ×2 uses

```ts
export type PlanIdentity
```

A brainstorm plan (contract waves-list-answer, tree): `key` `<basename of the brainstorm repo>/<plan_name>`, `name` its `plan_name`; a store no plan record claims: `key` the store.

<a id="interface-RunsInput"></a>

**`RunsInput`** · `packages/agent-factory/src/views/view-rows.ts:571` · type · ×1 files · ×1 uses

```ts
export type RunsInput
```

What the agents table and the session's cost are built from.

<a id="interface-TreeFold"></a>

**`TreeFold`** · `packages/agent-factory/src/views/view-rows.ts:106-110` · type · ×1 files · ×1 uses

```ts
export type TreeFold
```

An ended wave outside the listing for the tree: the fields of its fold and kept record its row and the totals read.

<a id="interface-factoryTree"></a>

**`factoryTree`** · `packages/agent-factory/src/views/view-rows.ts:612-649` · function · ×1 files · ×1 uses

```ts
export function factoryTree(read: TreeInput, now: string): FactoryTree
```

`now`: ISO time, the end of everything still open.

<a id="interface-sessionCost"></a>

**`sessionCost`** · `packages/agent-factory/src/views/view-rows.ts:597-599` · function · ×1 files · ×1 uses

```ts
export function sessionCost(input: RunsInput): number | null
```

The cost of the session's runs in dollars, null while unknown: the tree's `header.cost`.
