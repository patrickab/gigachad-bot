# `packages/agent-factory/src/plan/report-finding.ts`

Stores what factory agents report through the `report_finding` tool, stamped with their task, wave, plan and commit.

Consumes:
- The thread's record for its role, categories and work
- `memory-store` for the tool's text, its argument checks and the findings log

Provides:
- A checked, structured report in the repository's findings log
- Each stored report wakes the repository's explainer

## Directory

- [`packages/agent-factory/src/plan/`](../plan.md)

## Imports

- [`packages/agent-factory/src/agents/explainers.ts`](../agents/explainers.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/base/agent-values.ts`](../base/agent-values.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](brainstorm.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](plan-state.ts.md)
- [`packages/agent-factory/src/plan/plan-store.ts`](plan-store.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/agent-tools.ts`](../actions/agent-tools.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`reportFindingTool`](#interface-reportFindingTool) | function | ×2 | ×3 | The tool as an agent with `categories` is shown it. | `packages/agent-factory/src/plan/report-finding.ts:46-55` |
| [`reportAgentFinding`](#interface-reportAgentFinding) | function | ×1 | ×1 | Stores the report of a factory agent in its repository's log; answers the text for the agent. | `packages/agent-factory/src/plan/report-finding.ts:77-83` |
| [`reportThreadFinding`](#interface-reportThreadFinding) | function | ×1 | ×1 | Stores the report of the engine thread `session`; answers the text for the agent. | `packages/agent-factory/src/plan/report-finding.ts:65-68` |
| [`taskWork`](#interface-taskWork) | constant | ×1 | ×1 |  | `packages/agent-factory/src/plan/report-finding.ts:109` |
| [`threadFindingCategories`](#interface-threadFindingCategories) | function | ×1 | ×1 | The categories the thread `session` was launched with. | `packages/agent-factory/src/plan/report-finding.ts:60-62` |
| [`AgentWork`](#interface-AgentWork) | interface | ×0 | ×0 | The factory work an agent does; a missing or empty field: none. `plan`: the plan store's name. | `packages/agent-factory/src/plan/report-finding.ts:30-34` |
| [`FindingReporter`](#interface-FindingReporter) | interface | ×0 | ×0 | Who reports: `session` is the thread's id, `cwd` its folder. | `packages/agent-factory/src/plan/report-finding.ts:37-43` |
| [`planChat`](#interface-planChat) | function | ×0 | ×0 | The chat the plan of the store `plan` came from; undefined when the store is no plan or its records name none. | `packages/agent-factory/src/plan/report-finding.ts:132-138` |

<a id="interface-reportFindingTool"></a>

**`reportFindingTool`** · `packages/agent-factory/src/plan/report-finding.ts:46-55` · function · ×2 files · ×3 uses

```ts
export function reportFindingTool(categories: FindingCategories)
```

The tool as an agent with `categories` is shown it.

<a id="interface-reportAgentFinding"></a>

**`reportAgentFinding`** · `packages/agent-factory/src/plan/report-finding.ts:77-83` · function · ×1 files · ×1 uses

```ts
export async function reportAgentFinding(input: Record<string, unknown>, reporter: FindingReporter): Promise<string>
```

Stores the report of a factory agent in its repository's log; answers the text for the agent.

<a id="interface-reportThreadFinding"></a>

**`reportThreadFinding`** · `packages/agent-factory/src/plan/report-finding.ts:65-68` · function · ×1 files · ×1 uses

```ts
export async function reportThreadFinding(input: Record<string, unknown>, session: string, cwd: string): Promise<string>
```

Stores the report of the engine thread `session`; answers the text for the agent.

<a id="interface-taskWork"></a>

**`taskWork`** · `packages/agent-factory/src/plan/report-finding.ts:109` · constant · ×1 files · ×1 uses

```ts
export const taskWork
```

<a id="interface-threadFindingCategories"></a>

**`threadFindingCategories`** · `packages/agent-factory/src/plan/report-finding.ts:60-62` · function · ×1 files · ×1 uses

```ts
export async function threadFindingCategories(session: string): Promise<FindingCategories>
```

The categories the thread `session` was launched with.

<a id="interface-AgentWork"></a>

**`AgentWork`** · `packages/agent-factory/src/plan/report-finding.ts:30-34` · interface · ×0 files · ×0 uses

```ts
export interface AgentWork
```

The factory work an agent does; a missing or empty field: none. `plan`: the plan store's name.

<a id="interface-FindingReporter"></a>

**`FindingReporter`** · `packages/agent-factory/src/plan/report-finding.ts:37-43` · interface · ×0 files · ×0 uses

```ts
export interface FindingReporter
```

Who reports: `session` is the thread's id, `cwd` its folder.

<a id="interface-planChat"></a>

**`planChat`** · `packages/agent-factory/src/plan/report-finding.ts:132-138` · function · ×0 files · ×0 uses

```ts
export async function planChat(plan: string): Promise<string | undefined>
```

The chat the plan of the store `plan` came from; undefined when the store is no plan or its records name none.
