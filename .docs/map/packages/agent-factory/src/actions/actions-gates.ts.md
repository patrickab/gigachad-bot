# `packages/agent-factory/src/actions/actions-gates.ts`

Action that runs a branch's merge checks in the background, and the notice of how that run ended

Such a run is called a gate proof: it shows whether a branch is green before a wave of tasks is declared on it. The call answers at once and the calling session is told when the proof ends or is interrupted.

Consumes:
- The proof runner, which works on a fresh worktree of the branch's tip
- The branch checked out in the caller's directory, when none is given

Provides:
- A started proof
- Notices per ended or interrupted proof, keyed by proof and event so each is told once

Facts:
- A failing or interrupted proof makes a notice that needs an answer; a passed or flaky one a quiet line
- A proof started without a session makes no notice; it is watched with tasks.wait

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/central-worktree/central.ts`](../central-worktree/central.ts.md)
- [`packages/agent-factory/src/notify/notify.ts`](../notify/notify.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action-loading.ts`](action-loading.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`GATES`](#interface-GATES) | constant | ×0 | ×0 |  | `packages/agent-factory/src/actions/actions-gates.ts:30-55` |

<a id="interface-GATES"></a>

**`GATES`** · `packages/agent-factory/src/actions/actions-gates.ts:30-55` · constant · ×0 files · ×0 uses

```ts
export const GATES
```
