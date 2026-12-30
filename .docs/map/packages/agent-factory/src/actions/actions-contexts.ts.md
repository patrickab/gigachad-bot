# `packages/agent-factory/src/actions/actions-contexts.ts`

Action that shows what an agent was given at each launch: its first context, part by part, and its cache share

Used to find out why an agent acted on something it should or should not have known. The agent is named by a handle of the form `<type>:<id>`, as the agents table, tasks and scouts report it.

Consumes:
- The session records an agent handle leads to
- The contexts recorded per session at launch

Provides:
- Every recorded launch of an agent across all its sessions, ordered by time

Invariants:
- The type in the handle must be a known model role, a task role or a former agent role, so stored records stay readable

Facts:
- An agent without a recorded context answers an empty list, not an error
- The card prints the whole text of the latest launch only; earlier ones appear as one row each

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](../agents/agent-roles.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/action-loading.ts`](action-loading.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`CONTEXTS`](#interface-CONTEXTS) | constant | ×0 | ×0 |  | `packages/agent-factory/src/actions/actions-contexts.ts:35-57` |

<a id="interface-CONTEXTS"></a>

**`CONTEXTS`** · `packages/agent-factory/src/actions/actions-contexts.ts:35-57` · constant · ×0 files · ×0 uses

```ts
export const CONTEXTS
```
