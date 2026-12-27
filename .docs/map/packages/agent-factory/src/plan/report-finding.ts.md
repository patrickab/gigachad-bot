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
- [`packages/agent-factory/src/plan/feedback.ts`](feedback.ts.md)
- [`packages/agent-factory/src/plan/plan-state.ts`](plan-state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)

## Imported by

- [`packages/agent-factory/scripts/import-feedback.ts`](../../scripts/import-feedback.ts.md)
- [`packages/agent-factory/src/actions/agent-tools.ts`](../actions/agent-tools.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](../pi/task-session.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`reportFindingTool`](#interface-reportFindingTool) | function | ×2 | ×3 | The tool as an agent with `categories` is shown it. | `packages/agent-factory/src/plan/report-finding.ts:48-57` |
| [`planChat`](#interface-planChat) | function | ×1 | ×1 | The chat the plan of the store `plan` came from; undefined when the store is no plan or its records name none. | `packages/agent-factory/src/plan/report-finding.ts:149-155` |
| [`reportAgentFinding`](#interface-reportAgentFinding) | function | ×1 | ×1 | Stores the report of a factory agent in its repository's log; answers the text for the agent. | `packages/agent-factory/src/plan/report-finding.ts:94-100` |
| [`reportThreadFeedback`](#interface-reportThreadFeedback) | function | ×1 | ×1 | Stores a call of the old tool `feedback` of the engine thread `session`; answers the text for the agent. | `packages/agent-factory/src/plan/report-finding.ts:73-85` |
| [`reportThreadFinding`](#interface-reportThreadFinding) | function | ×1 | ×1 | Stores the report of the engine thread `session`; answers the text for the agent. | `packages/agent-factory/src/plan/report-finding.ts:67-70` |
| [`taskWork`](#interface-taskWork) | constant | ×1 | ×1 |  | `packages/agent-factory/src/plan/report-finding.ts:126` |
| [`threadFindingCategories`](#interface-threadFindingCategories) | function | ×1 | ×1 | The categories the thread `session` was launched with. | `packages/agent-factory/src/plan/report-finding.ts:62-64` |
| [`AgentWork`](#interface-AgentWork) | interface | ×0 | ×0 | The factory work an agent does; a missing or empty field: none. `plan`: the plan store's name. | `packages/agent-factory/src/plan/report-finding.ts:32-36` |
| [`FindingReporter`](#interface-FindingReporter) | interface | ×0 | ×0 | Who reports: `session` is the thread's id, `cwd` its folder. | `packages/agent-factory/src/plan/report-finding.ts:39-45` |

<a id="interface-reportFindingTool"></a>

**`reportFindingTool`** · `packages/agent-factory/src/plan/report-finding.ts:48-57` · function · ×2 files · ×3 uses

```ts
export function reportFindingTool(categories: FindingCategories)
```

The tool as an agent with `categories` is shown it.

<a id="interface-planChat"></a>

**`planChat`** · `packages/agent-factory/src/plan/report-finding.ts:149-155` · function · ×1 files · ×1 uses

```ts
export async function planChat(plan: string): Promise<string | undefined>
```

The chat the plan of the store `plan` came from; undefined when the store is no plan or its records name none.

<a id="interface-reportAgentFinding"></a>

**`reportAgentFinding`** · `packages/agent-factory/src/plan/report-finding.ts:94-100` · function · ×1 files · ×1 uses

```ts
export async function reportAgentFinding(input: Record<string, unknown>, reporter: FindingReporter): Promise<string>
```

Stores the report of a factory agent in its repository's log; answers the text for the agent.

<a id="interface-reportThreadFeedback"></a>

**`reportThreadFeedback`** · `packages/agent-factory/src/plan/report-finding.ts:73-85` · function · ×1 files · ×1 uses

```ts
export async function reportThreadFeedback(feedback: FeedbackParams, session: string, cwd: string): Promise<string>
```

Stores a call of the old tool `feedback` of the engine thread `session`; answers the text for the agent.

<a id="interface-reportThreadFinding"></a>

**`reportThreadFinding`** · `packages/agent-factory/src/plan/report-finding.ts:67-70` · function · ×1 files · ×1 uses

```ts
export async function reportThreadFinding(input: Record<string, unknown>, session: string, cwd: string): Promise<string>
```

Stores the report of the engine thread `session`; answers the text for the agent.

<a id="interface-taskWork"></a>

**`taskWork`** · `packages/agent-factory/src/plan/report-finding.ts:126` · constant · ×1 files · ×1 uses

```ts
export const taskWork
```

<a id="interface-threadFindingCategories"></a>

**`threadFindingCategories`** · `packages/agent-factory/src/plan/report-finding.ts:62-64` · function · ×1 files · ×1 uses

```ts
export async function threadFindingCategories(session: string): Promise<FindingCategories>
```

The categories the thread `session` was launched with.

<a id="interface-AgentWork"></a>

**`AgentWork`** · `packages/agent-factory/src/plan/report-finding.ts:32-36` · interface · ×0 files · ×0 uses

```ts
export interface AgentWork
```

The factory work an agent does; a missing or empty field: none. `plan`: the plan store's name.

<a id="interface-FindingReporter"></a>

**`FindingReporter`** · `packages/agent-factory/src/plan/report-finding.ts:39-45` · interface · ×0 files · ×0 uses

```ts
export interface FindingReporter
```

Who reports: `session` is the thread's id, `cwd` its folder.
