# `packages/agent-factory/src/actions/actions-explainers.ts`

Actions that wake, clean up and query the agent that explains a repository's reported findings

The explainer is a background agent that explains findings reported about a repository. These actions let programs and the user's clean-up button start it or ask what it does.

Consumes:
- The explainer's runs and state (`agents/explainers.ts`)
- Any folder of a git repository, resolved to its primary checkout; no factory.yaml or registration needed

Provides:
- `explainers.wake`: starts the explainer where work waits and none runs, safe to repeat; without `repo` for every repository woken before
- `explainers.cleanUp`: has all open findings of the repository checked in the background and answers at once
- `explainers.get`: what runs now and what waits

Facts:
- The actions have no view, so no agent is offered them
- From a sandbox, wake starts nothing and only answers, and clean-up is refused

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/agents/explainers.ts`](../agents/explainers.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action-loading.ts`](action-loading.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`EXPLAINERS`](#interface-EXPLAINERS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/actions/actions-explainers.ts:15-48` |

<a id="interface-EXPLAINERS"></a>

**`EXPLAINERS`** · `packages/agent-factory/src/actions/actions-explainers.ts:15-48` · constant · ×0 files · ×0 uses

```ts
export const EXPLAINERS
```
