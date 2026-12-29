# `packages/agent-factory/src/actions/calling-agent.ts`

Works out who calls a graph action and which repository's brainstorm the call is about

Architects, orchestrators and planners work in the brainstorm their plan belongs to, although their folder may be of another repository. The identity comes from the agent's values or the calling session, never from a parameter.

Consumes:
- The agent values of the running agent (role, plan, wave, run)
- Plan stores, for the brainstorm repository of an architect's or orchestrator's plan

Provides:
- The brainstorm repository alone, for reads, which need no session
- Repository and author of a change: a supervisor, architect, orchestrator or planner

Invariants:
- A factory agent that names a `repo` other than its own brainstorm's is refused

Facts:
- A caller without a role value counts as supervisor, which needs a session id to change something
- An orchestrator is known by its role value before any session, since its call runs with its supervisor's origin
- Other roles cannot change the graph, but the repository lookup for reads does not refuse them

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/agent-values.ts`](../base/agent-values.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/graph-apply.ts`](../plan/graph-apply.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](../plan/plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](../plan/plan-store.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/actions-graph.ts`](actions-graph.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`brainstormRepoOfCall`](#interface-brainstormRepoOfCall) | function | ×1 | ×2 | Only the repository: for reads, which need no session. | `packages/agent-factory/src/actions/calling-agent.ts:57-60` |
| [`callingAgent`](#interface-callingAgent) | function | ×1 | ×1 |  | `packages/agent-factory/src/actions/calling-agent.ts:72-76` |
| [`CallingAgent`](#interface-CallingAgent) | type | ×0 | ×0 | The primary checkout of the repository whose brainstorm a call is about, and who calls. | `packages/agent-factory/src/actions/calling-agent.ts:18` |

<a id="interface-brainstormRepoOfCall"></a>

**`brainstormRepoOfCall`** · `packages/agent-factory/src/actions/calling-agent.ts:57-60` · function · ×1 files · ×2 uses

```ts
export async function brainstormRepoOfCall(repo: string | undefined, { cwd }: ActionContext): Promise<string>
```

Only the repository: for reads, which need no session.

<a id="interface-callingAgent"></a>

**`callingAgent`** · `packages/agent-factory/src/actions/calling-agent.ts:72-76` · function · ×1 files · ×1 uses

```ts
export async function callingAgent(repo: string | undefined, context: ActionContext): Promise<CallingAgent>
```

<a id="interface-CallingAgent"></a>

**`CallingAgent`** · `packages/agent-factory/src/actions/calling-agent.ts:18` · type · ×0 files · ×0 uses

```ts
export type CallingAgent
```

The primary checkout of the repository whose brainstorm a call is about, and who calls.
