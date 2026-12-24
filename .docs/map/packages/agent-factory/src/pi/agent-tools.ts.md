# `packages/agent-factory/src/pi/agent-tools.ts`

The table of factory tools that agents call, implemented once for both Pi sessions and engine threads

Factory agents run either inside Pi or as threads of another engine, and both must get the same tools with the same behaviour. This table holds each tool independent of Pi: the tool server offers it to threads, and Pi agents get the same definitions registered as Pi tools. A second, smaller table serves a thread bound as supervisor, the session that oversees plans and waves.

Consumes:
- The current agent's values, read at each call: the assignment file on Pi, the thread record on a thread
- The checkout's CLI for the schemas of `factory` and `scout`, and to run `factory` calls
- The task record and task log of a coder thread, found by the task id in its thread record
- The supervisor binding and brainstorm mark of a thread session, for the supervisor table

Provides:
- One implementation of each shared tool for Pi agents and thread agents
- A supervisor thread's `factory` and `brainstorm`, each answer headed once by what changed in its brainstorm records
- The current role child (reviewer, orchestrator, architect) and its ids, told from the agent values
- The check whether a role's tool list names a tool

Invariants:
- `cwd` and session id come from the call, never from the model
- A coder thread's tools never write the task log: asks and notes go to the task's tool outbox, since the task runner is the log's one writer; a handover note goes to the receiving task at once instead
- The turn-ending tools (`submit_verdict`, `orchestration_done`, `architect_done`) stay out of the table: on a thread they are the role's typed handoff
- A supervisor digest is marked as told only after the tool answered without throwing

State:
- Process-wide: the schemas read from the CLI, cached on first use, and one scout tracker; each thread call runs in a child process of its own, so calls do not share the tracker

Facts:
- Wrap a tool over its prototype, never by spreading it: a spread runs the lazy schema getters at import and starts the CLI
- Ids are getters because a warm Pi serves another agent at its next assignment; copying them at registration would freeze the first agent's
- `factory` cannot be registered in Pi from this table: Pi's version has its role's own schema and cards
- A thread's `factory` shows the orchestrator's schema to every role but a bound supervisor, whose own table has the supervisor's; the CLI child is what refuses an action outside the caller's role
- A thread coder's ask cannot end its run, so the answer tells the coder to end its turn
- In Pi a tool of this table runs in the process's cwd, not in the context's cwd
- A coder's map tools work at a snapshot commit of its working tree, because the factory commits a coder's work only after its turn

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](../agents/agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](../agents/agent-roles.ts.md)
- [`packages/agent-factory/src/agents/agent-runs.ts`](../agents/agent-runs.ts.md)
- [`packages/agent-factory/src/agents/scouts.ts`](../agents/scouts.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](../agents/tool-server.ts.md)
- [`packages/agent-factory/src/base/decision-ask.ts`](../base/decision-ask.ts.md)
- [`packages/agent-factory/src/base/git.ts`](../base/git.ts.md)
- [`packages/agent-factory/src/base/run.ts`](../base/run.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/pi/agent-values.ts`](agent-values.ts.md)
- [`packages/agent-factory/src/pi/brainstorm-session.ts`](brainstorm-session.ts.md)
- [`packages/agent-factory/src/pi/feedback-tool.ts`](feedback-tool.ts.md)
- [`packages/agent-factory/src/pi/git-tool.ts`](git-tool.ts.md)
- [`packages/agent-factory/src/pi/map-tools.ts`](map-tools.ts.md)
- [`packages/agent-factory/src/pi/read-only-bash.ts`](read-only-bash.ts.md)
- [`packages/agent-factory/src/pi/scout-tool.ts`](scout-tool.ts.md)
- [`packages/agent-factory/src/pi/task-session.ts`](task-session.ts.md)
- [`packages/agent-factory/src/pi/tool.ts`](tool.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/plan/brainstorm.ts`](../plan/brainstorm.ts.md)
- [`packages/agent-factory/src/pool/app-claims.ts`](../pool/app-claims.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/review-browser.ts`](../task/review-browser.ts.md)
- [`packages/agent-factory/src/task/reviewer.ts`](../task/reviewer.ts.md)
- [`packages/agent-factory/src/task/session-inbox.ts`](../task/session-inbox.ts.md)
- [`packages/agent-factory/src/task/state.ts`](../task/state.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)
- [`packages/agent-factory/src/task/tool-outbox.ts`](../task/tool-outbox.ts.md)
- [`packages/agent-factory/src/views/agent-view.ts`](../views/agent-view.ts.md)
- [`packages/agent-factory/src/wave/contracts.ts`](../wave/contracts.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)
- [`packages/agent-factory/src/wave/wave-update.ts`](../wave/wave-update.ts.md)

## Imported by

- [`packages/agent-factory/src/agent-call.ts`](../agent-call.ts.md)
- [`packages/agent-factory/src/agents/tool-server-runner.ts`](../agents/tool-server-runner.ts.md)
- [`packages/agent-factory/src/pi/git-tool.ts`](git-tool.ts.md)
- [`packages/agent-factory/src/pi/index.ts`](index.ts.md)
- [`packages/agent-factory/src/pi/read-only-bash.ts`](read-only-bash.ts.md)
- [`packages/agent-factory/src/pi/reviewer-tool.ts`](reviewer-tool.ts.md)
- [`packages/agent-factory/src/pi/scout-map-write.ts`](scout-map-write.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AgentTool`](#interface-AgentTool) | interface | ×5 | ×6 | `parameters`: a JSON schema of type object; `label` and `promptSnippet` serve Pi only. | `packages/agent-factory/src/pi/agent-tools.ts:71-79` |
| [`AGENT_TOOLS`](#interface-AGENT_TOOLS) | constant | ×3 | ×3 |  | `packages/agent-factory/src/pi/agent-tools.ts:556-572` |
| [`AgentToolResult`](#interface-AgentToolResult) | type | ×3 | ×4 |  | `packages/agent-factory/src/pi/agent-tools.ts:68` |
| [`registerAgentTools`](#interface-registerAgentTools) | function | ×3 | ×5 | Registers the table's tools `names` in Pi; never `factory`, whose Pi tool is `registerFactoryTool`'s. | `packages/agent-factory/src/pi/agent-tools.ts:600-606` |
| [`SUPERVISOR_AGENT_TOOLS`](#interface-SUPERVISOR_AGENT_TOOLS) | constant | ×2 | ×2 |  | `packages/agent-factory/src/pi/agent-tools.ts:574` |
| [`CHILD_ROLES`](#interface-CHILD_ROLES) | constant | ×1 | ×1 |  | `packages/agent-factory/src/pi/agent-tools.ts:119` |
| [`ChildRole`](#interface-ChildRole) | type | ×1 | ×1 |  | `packages/agent-factory/src/pi/agent-tools.ts:120` |
| [`NOTIFY_TOOL`](#interface-NOTIFY_TOOL) | constant | ×1 | ×0 |  | `packages/agent-factory/src/pi/agent-tools.ts:81` |
| [`ReviewerIds`](#interface-ReviewerIds) | interface | ×1 | ×1 | Whose reviewer this is: the wave, the task under review (null: none) and the plan store (null: none). | `packages/agent-factory/src/pi/agent-tools.ts:84-88` |
| [`architectStore`](#interface-architectStore) | constant | ×1 | ×1 |  | `packages/agent-factory/src/pi/agent-tools.ts:117` |
| [`childRole`](#interface-childRole) | function | ×1 | ×1 | Which role child the current values name. | `packages/agent-factory/src/pi/agent-tools.ts:123-127` |
| [`isToolOfRole`](#interface-isToolOfRole) | function | ×1 | ×1 | Whether `role`'s tool list (its factory tools and other tools) names `tool`; an unknown role names none. | `packages/agent-factory/src/pi/agent-tools.ts:577-581` |
| [`notifySupervisorTool`](#interface-notifySupervisorTool) | function | ×1 | ×1 | `notify_supervisor` of the reviewer `ids` names: one quiet notice; the review goes on. | `packages/agent-factory/src/pi/agent-tools.ts:300-318` |
| [`orchestratorIds`](#interface-orchestratorIds) | constant | ×1 | ×1 | Read at each use: a warm pi runs another agent at its next assignment. | `packages/agent-factory/src/pi/agent-tools.ts:98-105` |
| [`registerAgentTool`](#interface-registerAgentTool) | function | ×1 | ×2 | Registers `tool` in Pi; the call's cwd is the pi's own. | `packages/agent-factory/src/pi/agent-tools.ts:584-597` |
| [`reviewerIds`](#interface-reviewerIds) | constant | ×1 | ×1 |  | `packages/agent-factory/src/pi/agent-tools.ts:106-116` |
| [`roleFeedbackContext`](#interface-roleFeedbackContext) | function | ×1 | ×1 | Whose feedback a role child's is: an orchestrator's is its wave's own. | `packages/agent-factory/src/pi/agent-tools.ts:130-133` |
| [`AgentToolCall`](#interface-AgentToolCall) | type | ×0 | ×0 |  | `packages/agent-factory/src/pi/agent-tools.ts:67` |
| [`requiredValue`](#interface-requiredValue) | function | ×0 | ×0 | The value `name` of the current agent; refused when the agent is not one that has it. | `packages/agent-factory/src/pi/agent-tools.ts:91-95` |

<a id="interface-AgentTool"></a>

**`AgentTool`** · `packages/agent-factory/src/pi/agent-tools.ts:71-79` · interface · ×5 files · ×6 uses

```ts
export interface AgentTool
```

`parameters`: a JSON schema of type object; `label` and `promptSnippet` serve Pi only.

<a id="interface-AGENT_TOOLS"></a>

**`AGENT_TOOLS`** · `packages/agent-factory/src/pi/agent-tools.ts:556-572` · constant · ×3 files · ×3 uses

```ts
export const AGENT_TOOLS: readonly AgentTool[]
```

<a id="interface-AgentToolResult"></a>

**`AgentToolResult`** · `packages/agent-factory/src/pi/agent-tools.ts:68` · type · ×3 files · ×4 uses

```ts
export type AgentToolResult
```

<a id="interface-registerAgentTools"></a>

**`registerAgentTools`** · `packages/agent-factory/src/pi/agent-tools.ts:600-606` · function · ×3 files · ×5 uses

```ts
export function registerAgentTools(pi: ExtensionAPI, names: readonly string[]): void
```

Registers the table's tools `names` in Pi; never `factory`, whose Pi tool is `registerFactoryTool`'s.

<a id="interface-SUPERVISOR_AGENT_TOOLS"></a>

**`SUPERVISOR_AGENT_TOOLS`** · `packages/agent-factory/src/pi/agent-tools.ts:574` · constant · ×2 files · ×2 uses

```ts
export const SUPERVISOR_AGENT_TOOLS: readonly AgentTool[]
```

<a id="interface-CHILD_ROLES"></a>

**`CHILD_ROLES`** · `packages/agent-factory/src/pi/agent-tools.ts:119` · constant · ×1 files · ×1 uses

```ts
export const CHILD_ROLES
```

<a id="interface-ChildRole"></a>

**`ChildRole`** · `packages/agent-factory/src/pi/agent-tools.ts:120` · type · ×1 files · ×1 uses

```ts
export type ChildRole
```

<a id="interface-NOTIFY_TOOL"></a>

**`NOTIFY_TOOL`** · `packages/agent-factory/src/pi/agent-tools.ts:81` · constant · ×1 files · ×0 uses

```ts
export const NOTIFY_TOOL
```

<a id="interface-ReviewerIds"></a>

**`ReviewerIds`** · `packages/agent-factory/src/pi/agent-tools.ts:84-88` · interface · ×1 files · ×1 uses

```ts
export interface ReviewerIds
```

Whose reviewer this is: the wave, the task under review (null: none) and the plan store (null: none).

<a id="interface-architectStore"></a>

**`architectStore`** · `packages/agent-factory/src/pi/agent-tools.ts:117` · constant · ×1 files · ×1 uses

```ts
export const architectStore
```

<a id="interface-childRole"></a>

**`childRole`** · `packages/agent-factory/src/pi/agent-tools.ts:123-127` · function · ×1 files · ×1 uses

```ts
export function childRole(): ChildRole
```

Which role child the current values name.

<a id="interface-isToolOfRole"></a>

**`isToolOfRole`** · `packages/agent-factory/src/pi/agent-tools.ts:577-581` · function · ×1 files · ×1 uses

```ts
export function isToolOfRole(role: string, tool: string): boolean
```

Whether `role`'s tool list (its factory tools and other tools) names `tool`; an unknown role names none.

<a id="interface-notifySupervisorTool"></a>

**`notifySupervisorTool`** · `packages/agent-factory/src/pi/agent-tools.ts:300-318` · function · ×1 files · ×1 uses

```ts
export function notifySupervisorTool(ids: ReviewerIds): AgentTool
```

`notify_supervisor` of the reviewer `ids` names: one quiet notice; the review goes on.

<a id="interface-orchestratorIds"></a>

**`orchestratorIds`** · `packages/agent-factory/src/pi/agent-tools.ts:98-105` · constant · ×1 files · ×1 uses

```ts
export const orchestratorIds
```

Read at each use: a warm pi runs another agent at its next assignment.

<a id="interface-registerAgentTool"></a>

**`registerAgentTool`** · `packages/agent-factory/src/pi/agent-tools.ts:584-597` · function · ×1 files · ×2 uses

```ts
export function registerAgentTool(pi: ExtensionAPI, tool: AgentTool): void
```

Registers `tool` in Pi; the call's cwd is the pi's own.

<a id="interface-reviewerIds"></a>

**`reviewerIds`** · `packages/agent-factory/src/pi/agent-tools.ts:106-116` · constant · ×1 files · ×1 uses

```ts
export const reviewerIds: ReviewerIds
```

<a id="interface-roleFeedbackContext"></a>

**`roleFeedbackContext`** · `packages/agent-factory/src/pi/agent-tools.ts:130-133` · function · ×1 files · ×1 uses

```ts
export function roleFeedbackContext(role: ChildRole): FeedbackContext
```

Whose feedback a role child's is: an orchestrator's is its wave's own.

<a id="interface-AgentToolCall"></a>

**`AgentToolCall`** · `packages/agent-factory/src/pi/agent-tools.ts:67` · type · ×0 files · ×0 uses

```ts
export type AgentToolCall
```

<a id="interface-requiredValue"></a>

**`requiredValue`** · `packages/agent-factory/src/pi/agent-tools.ts:91-95` · function · ×0 files · ×0 uses

```ts
export function requiredValue(name: string, role: string): string
```

The value `name` of the current agent; refused when the agent is not one that has it.
