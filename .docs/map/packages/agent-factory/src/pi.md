# `packages/agent-factory/src/pi`

?

## Parent

- [`packages/agent-factory/src/`](../src.md)

## Contents

| Name                                                   | Description |
| ------------------------------------------------------ | --- |
| [`agent-tools.ts`](pi/agent-tools.ts.md)               | The agent tool table: every factory tool an engine thread may get, Pi-free, by name. The tool server… |
| [`agent-values.ts`](pi/agent-values.ts.md)             | The values an agent's tools and hooks read: only from the assignment file of a slot's host pi, or, for an engine… |
| [`brainstorm-session.ts`](pi/brainstorm-session.ts.md) | The repository's brainstorm inside a factory session: a Pi session that holds no task and whose origin (session id) is… |
| [`cards-tui.ts`](pi/cards-tui.ts.md)                   | Factory cards in Pi's TUI: the readable form of every factory notice and `factory` tool result. The only module that… |
| [`defaults-command.ts`](pi/defaults-command.ts.md)     | `/factory-defaults`: shows the repository's tiers and roles and where each comes from: the `settings` section of… |
| [`factory-agent.ts`](pi/factory-agent.ts.md)           | The extension every factory pi loads first. One pi serves any role: the role (`FACTORY_AGENT_ROLE`) and the other agent… |
| [`feedback-tool.ts`](pi/feedback-tool.ts.md)           | The tool `feedback {kind, what, cost?, suggestion?}`: an agent reports a problem that cost runtime or context. |
| [`git-tool.ts`](pi/git-tool.ts.md)                     | A scout's read-only `git` tool: runs `git &lt;args>` without a shell, for the history the read tools cannot see. |
| [`index.ts`](pi/index.ts.md)                           | Agent factory's Pi extension: chooses the session's kind and runs the hooks of that kind only. |
| [`map-tools.ts`](pi/map-tools.ts.md)                   | The map tools of every agent over the `repo-map` package: `map_read` and `map_write`. |
| [`notifier.ts`](pi/notifier.ts.md)                     | Delivery of notifications into the Pi session that started a task or declared a wave, and into every supervisor session… |
| [`read-only-bash.ts`](pi/read-only-bash.ts.md)         | The read-only guard of `bash` for the roles that never write (reviewers, orchestrator, architect, scout): a command… |
| [`reviewer-tool.ts`](pi/reviewer-tool.ts.md)           | The factory tools of the role children: the wave's reviewer, orchestrator, architect (`factory-agent.ts` loads it). A… |
| [`scout-map-write.ts`](pi/scout-map-write.ts.md)       | The scout's factory tools in Pi, loaded by the factory entry (`factory-agent.ts`). |
| [`scout-tool.ts`](pi/scout-tool.ts.md)                 | The `scout` tool for supervisor sessions and factory agents: `scouts.start` with the caller's choice to wait. Refused… |
| [`supervisor-session.ts`](pi/supervisor-session.ts.md) | The extension's supervisor part: the notifier that delivers factory notices into a Pi session, and the waves widget. |
| [`task-detail-tui.ts`](pi/task-detail-tui.ts.md)       | A detail over the terminal UI, in a framed window that scrolls: a task (`taskDetail`), a wave's orchestrator… |
| [`task-session.ts`](pi/task-session.ts.md)             | A factory task's own session (`pi/index.ts` chooses it): the pipeline of the task, run inside its Pi session, its tools… |
| [`thread-supervisors.ts`](pi/thread-supervisors.ts.md) | Delivers factory notices to bound supervisor threads as one wake line each, from the tool server process. |
| [`tool.ts`](pi/tool.ts.md)                             | The `factory` tool in Pi: every core action for an agent, one tool call per action. Its name, description, schema and… |
| [`workspace-session.ts`](pi/workspace-session.ts.md)   | A session working in a workspace (`pi/index.ts` runs its hooks beside the supervisor's): its worktree follows the… |

## Imports from

- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/actions/`](actions.md)
- [`packages/agent-factory/src/agents/`](agents.md)
- [`packages/agent-factory/src/base/`](base.md)
- [`packages/agent-factory/src/notify/`](notify.md)
- [`packages/agent-factory/src/plan/`](plan.md)
- [`packages/agent-factory/src/pool/`](pool.md)
- [`packages/agent-factory/src/stats/`](stats.md)
- [`packages/agent-factory/src/task/`](task.md)
- [`packages/agent-factory/src/views/`](views.md)
- [`packages/agent-factory/src/wave/`](wave.md)
- [`packages/agent-factory/src/workspace/`](workspace.md)

## Imported by

- [`packages/agent-factory/scripts/`](../scripts.md)
- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/agents/`](agents.md)
- [`packages/agent-factory/src/plan/`](plan.md)
- [`packages/agent-factory/src/pool/`](pool.md)
- [`packages/agent-factory/src/scenarios/`](scenarios.md)
- [`packages/agent-factory/src/task/`](task.md)
- [`packages/agent-factory/src/wave/`](wave.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AGENT_TOOLS`](pi/agent-tools.ts.md#interface-AGENT_TOOLS) | constant | ×2 | ×2 |  | `packages/agent-factory/src/pi/agent-tools.ts:556-572` |
| [`ASSIGNMENT_ENV`](pi/agent-values.ts.md#interface-ASSIGNMENT_ENV) | constant | ×2 | ×2 | Set only in the environment of a host's pi (and by an agent call): the absolute path of the assignment file. | `packages/agent-factory/src/pi/agent-values.ts:18` |
| [`AgentTool`](pi/agent-tools.ts.md#interface-AgentTool) | interface | ×2 | ×3 | `parameters`: a JSON schema of type object; `label` and `promptSnippet` serve Pi only. | `packages/agent-factory/src/pi/agent-tools.ts:71-79` |
| [`SUPERVISOR_AGENT_TOOLS`](pi/agent-tools.ts.md#interface-SUPERVISOR_AGENT_TOOLS) | constant | ×2 | ×2 |  | `packages/agent-factory/src/pi/agent-tools.ts:574` |
| [`AGENT_VALUE_NAMES`](pi/agent-values.ts.md#interface-AGENT_VALUE_NAMES) | constant | ×1 | ×1 | Every variable name an agent's tools or hooks read as an agent value. | `packages/agent-factory/src/pi/agent-values.ts:26-49` |
| [`AgentToolResult`](pi/agent-tools.ts.md#interface-AgentToolResult) | type | ×1 | ×2 |  | `packages/agent-factory/src/pi/agent-tools.ts:68` |
| [`OrchestrationDoneParams`](pi/reviewer-tool.ts.md#interface-OrchestrationDoneParams) | type | ×1 | ×1 |  | `packages/agent-factory/src/pi/reviewer-tool.ts:91` |
| [`isToolOfRole`](pi/agent-tools.ts.md#interface-isToolOfRole) | function | ×1 | ×1 | Whether `role`'s tool list (its factory tools and other tools) names `tool`; an unknown role names none. | `packages/agent-factory/src/pi/agent-tools.ts:577-581` |
| [`recordArchitecture`](pi/reviewer-tool.ts.md#interface-recordArchitecture) | function | ×1 | ×1 | `architect_done`'s effect: checks the decisions and that the plan's store `store` holds every contract named. | `packages/agent-factory/src/pi/reviewer-tool.ts:171-179` |
| [`recordOrchestration`](pi/reviewer-tool.ts.md#interface-recordOrchestration) | function | ×1 | ×1 | `orchestration_done`'s effect: checks the closing and adds its decisions as a fact of the wave's own contract; answers… | `packages/agent-factory/src/pi/reviewer-tool.ts:157-168` |
| [`retitleSessionTask`](pi/task-session.ts.md#interface-retitleSessionTask) | function | ×1 | ×1 | Sets the title of the task in the Pi session `sessionId`: its record and, for a wave's task, the wave's `update` event. | `packages/agent-factory/src/pi/task-session.ts:148-161` |
| [`sessionWave`](pi/task-session.ts.md#interface-sessionWave) | function | ×1 | ×1 | The wave of the task in the Pi session `sessionId` (null: none) and why the task's merge must not land now… | `packages/agent-factory/src/pi/task-session.ts:128-145` |
| [`startNotifier`](pi/notifier.ts.md#interface-startNotifier) | function | ×1 | ×1 |  | `packages/agent-factory/src/pi/notifier.ts:58-221` |
| [`startThreadSupervisors`](pi/thread-supervisors.ts.md#interface-startThreadSupervisors) | function | ×1 | ×1 |  | `packages/agent-factory/src/pi/thread-supervisors.ts:44-103` |

**`AGENT_TOOLS`** · `packages/agent-factory/src/pi/agent-tools.ts:556-572` · constant · ×2 files · ×2 uses

```ts
export const AGENT_TOOLS: readonly AgentTool[]
```

**`ASSIGNMENT_ENV`** · `packages/agent-factory/src/pi/agent-values.ts:18` · constant · ×2 files · ×2 uses

```ts
export const ASSIGNMENT_ENV
```

Set only in the environment of a host's pi (and by an agent call): the absolute path of the assignment file.

**`AgentTool`** · `packages/agent-factory/src/pi/agent-tools.ts:71-79` · interface · ×2 files · ×3 uses

```ts
export interface AgentTool
```

`parameters`: a JSON schema of type object; `label` and `promptSnippet` serve Pi only.

**`SUPERVISOR_AGENT_TOOLS`** · `packages/agent-factory/src/pi/agent-tools.ts:574` · constant · ×2 files · ×2 uses

```ts
export const SUPERVISOR_AGENT_TOOLS: readonly AgentTool[]
```

**`AGENT_VALUE_NAMES`** · `packages/agent-factory/src/pi/agent-values.ts:26-49` · constant · ×1 files · ×1 uses

```ts
export const AGENT_VALUE_NAMES: readonly string[]
```

Every variable name an agent's tools or hooks read as an agent value.

**`AgentToolResult`** · `packages/agent-factory/src/pi/agent-tools.ts:68` · type · ×1 files · ×2 uses

```ts
export type AgentToolResult
```

**`OrchestrationDoneParams`** · `packages/agent-factory/src/pi/reviewer-tool.ts:91` · type · ×1 files · ×1 uses

```ts
export type OrchestrationDoneParams
```

**`isToolOfRole`** · `packages/agent-factory/src/pi/agent-tools.ts:577-581` · function · ×1 files · ×1 uses

```ts
export function isToolOfRole(role: string, tool: string): boolean
```

Whether `role`'s tool list (its factory tools and other tools) names `tool`; an unknown role names none.

**`recordArchitecture`** · `packages/agent-factory/src/pi/reviewer-tool.ts:171-179` · function · ×1 files · ×1 uses

```ts
export async function recordArchitecture(store: string, params: ArchitectDoneParams): Promise<{ decisions: WaveDecision[]; specifications: SpecificationContracts[] }>
```

`architect_done`'s effect: checks the decisions and that the plan's store `store` holds every contract named.

**`recordOrchestration`** · `packages/agent-factory/src/pi/reviewer-tool.ts:157-168` · function · ×1 files · ×1 uses

```ts
export async function recordOrchestration(params: OrchestrationDoneParams, ids: { wave: string; plan: string }): Promise<OrchestrationClosing>
```

`orchestration_done`'s effect: checks the closing and adds its decisions as a fact of the wave's own contract; answers
the closing. Throws `invalid` for a blank summary, an entry without a valid audience or an incomplete decision.

**`retitleSessionTask`** · `packages/agent-factory/src/pi/task-session.ts:148-161` · function · ×1 files · ×1 uses

```ts
export async function retitleSessionTask(sessionId: string, title: string): Promise<void>
```

Sets the title of the task in the Pi session `sessionId`: its record and, for a wave's task, the wave's `update` event.

**`sessionWave`** · `packages/agent-factory/src/pi/task-session.ts:128-145` · function · ×1 files · ×1 uses

```ts
export async function sessionWave(sessionId: string): Promise<{ id: string; mergeRefusal: string | null; testFiles: string[]; key: string | null; plan: string | null } | null>
```

The wave of the task in the Pi session `sessionId` (null: none) and why the task's merge must not land now
(`mergeRefusal`, null when it may; invariant 2): a task of a wave whose review began (`reviewBegan`) would bring commits onto the wave's branch that
its gates and reviewer never saw, or that are lost once it merged. The plugin asks right before a task merges, so
no path (an action, a `/factory` command typed into the session, a resume) gets past it. A task outside a wave
merges as before. `testFiles`: the test files the wave's task names now, read at every call so a `tasks.update`
holds for the next round. `key` (null when the wave lists no such task) and `plan` name the task's gate runs and merge
in the run facts.

**`startNotifier`** · `packages/agent-factory/src/pi/notifier.ts:58-221` · function · ×1 files · ×1 uses

```ts
export function startNotifier(options: NotifierOptions): Notifier
```

**`startThreadSupervisors`** · `packages/agent-factory/src/pi/thread-supervisors.ts:44-103` · function · ×1 files · ×1 uses

```ts
export function startThreadSupervisors(options: ThreadSupervisorsOptions): { stop(): void }
```
