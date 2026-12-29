# `packages/agent-factory/src/actions/actions-planner.ts`

Actions that start and show the optional agent that reduces links between open plans' goals

The planner is an agent that reads the graph, the goals and the code, then unlinks, links and moves goals that have not started. It runs in the background only when somebody calls for it, and the calling session is told its end as one notice.

Consumes:
- The planner runs of the plan domain
- The current factory release, in which a start does its work
- The repository's brainstorm, for reading the latest run

Provides:
- `planner.start`: a background run over all or named open plans, answered at once
- `planner.get`: the latest run of a repository, null before the first
- The notice of an ended run to the session that started it, needing an answer when there is no result or there are goal conflicts

Invariants:
- The starting session is the call's `origin`, never a parameter; a run without one gives no notice

Facts:
- The notice text is what the agent reads and is kept whole; goal conflicts are marked as the owner's to decide
- A start runs in the current release because this process may run an older one

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/release-call.ts`](../base/release-call.ts.md)
- [`packages/agent-factory/src/base/release-roots.ts`](../base/release-roots.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/plan/planner.ts`](../plan/planner.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action-loading.ts`](action-loading.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PLANNER`](#interface-PLANNER) | constant | ×0 | ×0 |  | `packages/agent-factory/src/actions/actions-planner.ts:57-106` |

<a id="interface-PLANNER"></a>

**`PLANNER`** · `packages/agent-factory/src/actions/actions-planner.ts:57-106` · constant · ×0 files · ×0 uses

```ts
export const PLANNER
```
