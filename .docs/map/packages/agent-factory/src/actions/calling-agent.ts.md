# `packages/agent-factory/src/actions/calling-agent.ts`

Who calls a graph or message action and which brainstorm the call is about (contract graph-agents), from the agent…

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
- [`packages/agent-factory/src/actions/actions-messages.ts`](actions-messages.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`brainstormRepoOfCall`](#interface-brainstormRepoOfCall) | function | ×1 | ×2 | Only the repository: for reads, which need no session. | `packages/agent-factory/src/actions/calling-agent.ts:64-67` |
| [`callingAgent`](#interface-callingAgent) | function | ×1 | ×1 |  | `packages/agent-factory/src/actions/calling-agent.ts:80-84` |
| [`identifyCaller`](#interface-identifyCaller) | function | ×1 | ×1 | `callingAgent` for a call that changes no graph, so it needs no architect's run. | `packages/agent-factory/src/actions/calling-agent.ts:70-78` |
| [`CallingAgent`](#interface-CallingAgent) | type | ×0 | ×0 | The primary checkout of the repository whose brainstorm a call is about, and who calls. | `packages/agent-factory/src/actions/calling-agent.ts:18` |

<a id="interface-brainstormRepoOfCall"></a>

**`brainstormRepoOfCall`** · `packages/agent-factory/src/actions/calling-agent.ts:64-67` · function · ×1 files · ×2 uses

```ts
export async function brainstormRepoOfCall(repo: string | undefined, { cwd }: ActionContext): Promise<string>
```

Only the repository: for reads, which need no session.

<a id="interface-callingAgent"></a>

**`callingAgent`** · `packages/agent-factory/src/actions/calling-agent.ts:80-84` · function · ×1 files · ×1 uses

```ts
export async function callingAgent(repo: string | undefined, context: ActionContext): Promise<CallingAgent>
```

<a id="interface-identifyCaller"></a>

**`identifyCaller`** · `packages/agent-factory/src/actions/calling-agent.ts:70-78` · function · ×1 files · ×1 uses

```ts
export async function identifyCaller(repo: string | undefined, { cwd, origin }: ActionContext): Promise<FactoryAgent>
```

`callingAgent` for a call that changes no graph, so it needs no architect's run.

<a id="interface-CallingAgent"></a>

**`CallingAgent`** · `packages/agent-factory/src/actions/calling-agent.ts:18` · type · ×0 files · ×0 uses

```ts
export type CallingAgent
```

The primary checkout of the repository whose brainstorm a call is about, and who calls.
