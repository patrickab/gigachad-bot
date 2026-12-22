# `packages/agent-factory/src/views/view-rows.ts`

The factory tree and the agents table: the one view model every surface renders (`waves.list` answers it, the Pi widget…

## Directory

- [`packages/agent-factory/src/views/`](../views.md)

## Imports

- [`packages/agent-factory/src/agents/map-use.ts`](../agents/map-use.ts.md)
- [`packages/agent-factory/src/agents/metrics.ts`](../agents/metrics.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/brainstorm-graph.ts`](../plan/brainstorm-graph.ts.md)
- [`packages/agent-factory/src/views/agent-view.ts`](agent-view.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](cards.ts.md)
- [`packages/agent-factory/src/wave/wave-record.ts`](../wave/wave-record.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-views.ts`](../wave/wave-views.ts.md)

## Imported by

- [`packages/agent-factory/src/notify/notice-look.ts`](../notify/notice-look.ts.md)
- [`packages/agent-factory/src/pi/notifier.ts`](../pi/notifier.ts.md)
- [`packages/agent-factory/src/pi/supervisor-session.ts`](../pi/supervisor-session.ts.md)
- [`packages/agent-factory/src/views/tree-input.ts`](tree-input.ts.md)
- [`packages/agent-factory/src/views/view-fixtures.ts`](view-fixtures.ts.md)
- [`packages/agent-factory/src/views/wave-answers.ts`](wave-answers.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`TreeInput`](#interface-TreeInput) | type | ×5 | ×9 | What `factoryTree` and `agentTable` are built from: state files only. `ended`: the folds of the session's ended waves… | `packages/agent-factory/src/views/view-rows.ts:464-476` |
| [`LISTED_WINDOW`](#interface-LISTED_WINDOW) | constant | ×4 | ×4 | The agents window of a listing without `all`: its waves' window. | `packages/agent-factory/src/views/view-rows.ts:44` |
| [`agentTable`](#interface-agentTable) | function | ×3 | ×3 | The agents of `input.window`: every agent of the listed waves, and each plan agent and agent outside a wave that is… | `packages/agent-factory/src/views/view-rows.ts:550-558` |
| [`factoryTree`](#interface-factoryTree) | function | ×3 | ×3 | `now`: ISO time, the end of everything still open. | `packages/agent-factory/src/views/view-rows.ts:506-544` |
| [`TreeWave`](#interface-TreeWave) | type | ×2 | ×3 | A wave for the tree: its view with its agents and runs and when it began and ended. | `packages/agent-factory/src/views/view-rows.ts:41` |
| [`PlanIdentity`](#interface-PlanIdentity) | type | ×1 | ×2 | A brainstorm plan (contract waves-list-answer, tree): `key` `&lt;basename of the brainstorm repo>/&lt;plan_name>`, `name` its… | `packages/agent-factory/src/views/view-rows.ts:456` |

<a id="interface-TreeInput"></a>

**`TreeInput`** · `packages/agent-factory/src/views/view-rows.ts:464-476` · type · ×5 files · ×9 uses

```ts
export type TreeInput
```

What `factoryTree` and `agentTable` are built from: state files only. `ended`: the folds of the session's ended waves
left out of `waves`; `unknown`: those of them whose record could not be read or computed; `maps`, `planIdentities`:
by plan store, every store of `waves`, `ended` and `plans` has its identity; `others`: the agents outside the waves and plans (`sessionAgents`);
`workspaces`: the open workspaces of the listing; `window`: which agents the table's rows are; `at`: ISO, when it was read.

<a id="interface-LISTED_WINDOW"></a>

**`LISTED_WINDOW`** · `packages/agent-factory/src/views/view-rows.ts:44` · constant · ×4 files · ×4 uses

```ts
export const LISTED_WINDOW: Window
```

The agents window of a listing without `all`: its waves' window.

<a id="interface-agentTable"></a>

**`agentTable`** · `packages/agent-factory/src/views/view-rows.ts:550-558` · function · ×3 files · ×3 uses

```ts
export function agentTable(read: TreeInput, now: string): AgentTable
```

The agents of `input.window`: every agent of the listed waves, and each plan agent and agent outside a wave that is
active or started within the window before `now` (all of them for window `all`). `now`: ISO time.

<a id="interface-factoryTree"></a>

**`factoryTree`** · `packages/agent-factory/src/views/view-rows.ts:506-544` · function · ×3 files · ×3 uses

```ts
export function factoryTree(read: TreeInput, now: string): FactoryTree
```

`now`: ISO time, the end of everything still open.

<a id="interface-TreeWave"></a>

**`TreeWave`** · `packages/agent-factory/src/views/view-rows.ts:41` · type · ×2 files · ×3 uses

```ts
export type TreeWave
```

A wave for the tree: its view with its agents and runs and when it began and ended.

<a id="interface-PlanIdentity"></a>

**`PlanIdentity`** · `packages/agent-factory/src/views/view-rows.ts:456` · type · ×1 files · ×2 uses

```ts
export type PlanIdentity
```

A brainstorm plan (contract waves-list-answer, tree): `key` `<basename of the brainstorm repo>/<plan_name>`, `name` its `plan_name`; a store no plan record claims: `key` the store.
