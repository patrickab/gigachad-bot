# `packages/agent-factory/src/pi`

Connects the agent factory to Pi, the coding agent it runs on: the tools, hooks and terminal views of its sessions.

This directory lets agents and users work with the factory from inside a session. It serves supervisors, who direct the factory, coders, who work on one task, and the reviewing, planning and exploring agents. Agents that run as threads of harness-bridge's engine get their factory tools from one table; Pi agents get part of the same definitions, while `factory`, `scout`, `feedback` and the coder's question, note and map tools are registered for Pi separately over shared logic, so the two versions can differ. The shell of agents that must not change files is Pi's own in both, behind the same guard.

Pi enters through extensions. `index.ts` decides at every session start whether the session holds a task: `task-session.ts` then runs the coder's checks and merge, otherwise `supervisor-session.ts` brings notices, the waves widget and scouts (read-only exploring agents), and `workspace-session.ts` keeps a long-lived worktree in step with its target branch. `factory-agent.ts` is loaded first in every Pi process the factory keeps for its agents, which stays warm and serves one agent after another, and shows and allows only the tools of the role named in the current assignment file. Agents that run as engine threads do not load it; a reading role's thread loads `thread-shell.ts` first instead, which guards the shell and hands commands the agent's values. Factory actions run through `tool.ts` in a fresh process of the factory's command line, from the release the session loaded; only an action that starts work goes on into the release that work runs on. A coder session's task state is rebuilt from the entries the factory wrote into its session file, so an interrupted task is recognised at the next session start. Notifiers, widgets and scout tracking live in memory and end with their session or process; an engine session with open work leaves a record, by which `thread-supervisors.ts` delivers its notices once its process is gone.

## Boundaries

- Modules here run core actions through `tool.ts` in a child process of the CLI; two exceptions do such work in the calling process: the brainstorm tool starts an approved plan there when that process runs the current release, and `/factory models` reads and writes the model list itself
- The values of an agent's assignment are read through `agent-values.ts` at each use, never from the inherited process environment, because a warm process changes agents; a coder's task record and the schema of the `factory` tool are kept, and read again at each session start; `thread-shell.ts` puts a thread's values into the environment of its own Pi
- Each Pi event that `index.ts` handles is registered once, there, and passed to the kind of session that is current, the session start also to the task side; the recording of a supervisor's failed tool calls registers its own events from `supervisor-session.ts`
- The definitions in the shared tool table use nothing of Pi's session, because the tool server offers them to engine threads too
- `tool.ts`, and what a thread's tool call and a task runner load, import no Pi library but its schema builder, to keep those processes small and quick to start; the `factory` tool is therefore registered in Pi by `register-factory-tool.ts`, which loads the card renderer and with it Pi's libraries
- `thread-shell.ts` and `read-only-bash.ts` import at run time no other factory module than each other and `base/thread-record.ts`, which needs only Node, because every reading thread's start loads them

## Where to change

- Add or change a tool that both Pi agents and engine threads get: `packages/agent-factory/src/pi/agent-tools.ts`
- Change how a reviewer, orchestrator or architect hands in its result: `packages/agent-factory/src/pi/reviewer-tool.ts`
- Give agents' tools a new value from their assignment: `packages/agent-factory/src/pi/agent-values.ts`
- Allow or refuse a command in the shell or git tool of agents that must not change files: `packages/agent-factory/src/pi/read-only-bash.ts`
- Change how notices reach a supervisor, in Pi or as an engine thread: `packages/agent-factory/src/pi/notifier.ts`, `packages/agent-factory/src/pi/supervisor-session.ts`, `packages/agent-factory/src/pi/thread-supervisors.ts`
- Change what happens when a coder ends its turn: `packages/agent-factory/src/pi/task-session.ts`

## Parent

- [`packages/agent-factory/src/`](../src.md)

## Contents

| Name                                                         | Description |
| ------------------------------------------------------------ | --- |
| [`agent-tools.ts`](pi/agent-tools.ts.md)                     | The table of factory tools that agents call, implemented once for both Pi sessions and engine threads |
| [`agent-values.ts`](pi/agent-values.ts.md)                   | Reads what the current factory agent is assigned to: its role, task, wave, plan and system prompt |
| [`brainstorm-session.ts`](pi/brainstorm-session.ts.md)       | Gives a supervisor session its brainstorm tool and tells it what changed in its brainstorm records |
| [`cards-tui.ts`](pi/cards-tui.ts.md)                         | Draws factory notices and factory tool results as readable cards in the Pi terminal |
| [`cli-test-kit.ts`](pi/cli-test-kit.ts.md)                   | Test helper that speeds up tests of the Pi extension by reading its tool descriptions once per test file |
| [`defaults-command.ts`](pi/defaults-command.ts.md)           | The /factory-defaults command: shows a repository's model tiers and roles and where each setting comes from |
| [`factory-agent.ts`](pi/factory-agent.ts.md)                 | The first Pi extension of every factory agent: turns one Pi process into whichever role is assigned to it |
| [`feedback-tool.ts`](pi/feedback-tool.ts.md)                 | The tool with which factory agents report problems that cost them time or context |
| [`git-tool.ts`](pi/git-tool.ts.md)                           | A read-only git tool for agents that explore code and must not alter its history. |
| [`index.ts`](pi/index.ts.md)                                 | The agent factory's Pi extension: decides if a session works a task or supervises, and runs that kind's hooks |
| [`map-tools.ts`](pi/map-tools.ts.md)                         | The tools with which agents read and write the repository's map of directory overviews and file notes |
| [`notifier.ts`](pi/notifier.ts.md)                           | Watches the factory's records and delivers news of tasks, waves and scouts to the session that started them |
| [`read-only-bash.ts`](pi/read-only-bash.ts.md)               | Keeps the shell of agents that must not change files read-only, by refusing commands that write |
| [`register-factory-tool.ts`](pi/register-factory-tool.ts.md) | Registers the `factory` tool in a Pi session: `tool.ts` makes its calls, `cards-tui.ts` draws its results. |
| [`reviewer-tool.ts`](pi/reviewer-tool.ts.md)                 | Gives the reviewer, orchestrator and architect agents their tools and records what each ends its turn with |
| [`scout-map-write.ts`](pi/scout-map-write.ts.md)             | The Pi extension that gives a scout, the read-only exploring agent, its map and git tools and a guarded shell |
| [`scout-tool.ts`](pi/scout-tool.ts.md)                       | The tool that sends a scout to answer a question about the code, and tracks the report owed to the caller |
| [`supervisor-session.ts`](pi/supervisor-session.ts.md)       | What a Pi session without a task gets: factory notices, the waves widget, scouts and the brainstorm |
| [`task-detail-tui.ts`](pi/task-detail-tui.ts.md)             | The scrolling terminal window that shows one task, orchestrator, reviewer or architect in detail |
| [`task-session.ts`](pi/task-session.ts.md)                   | Runs a factory task inside its coder's Pi session: messages, coder tools, checks after each turn and the merge |
| [`test-preload.ts`](pi/test-preload.ts.md)                   | Makes tests start faster by loading a few large libraries only when one of their functions is called |
| [`thread-shell.ts`](pi/thread-shell.ts.md)                   | The shell of a reading role's engine thread (contract factory-thread-agents): the extension its Pi loads ahead of the… |
| [`thread-supervisors.ts`](pi/thread-supervisors.ts.md)       | Delivers factory notices to engine threads from outside their Pi process, as context added to the thread |
| [`tool.ts`](pi/tool.ts.md)                                   | How agents' factory tool calls and the Pi modules run factory actions: each in a fresh CLI process, free of Pi |
| [`workspace-session.ts`](pi/workspace-session.ts.md)         | Hooks of a Pi session in a factory workspace: syncs its worktree and keeps runs out while it lands |

## Entry points

- [`packages/agent-factory/src/pi/factory-agent.ts`](pi/factory-agent.ts.md) — Every factory agent's Pi process, loaded as its first extension
- [`packages/agent-factory/src/pi/index.ts`](pi/index.ts.md) — The agent factory's extension, loaded by Pi into a session

## Imports from

- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/actions/`](actions.md)
- [`packages/agent-factory/src/agents/`](agents.md)
- [`packages/agent-factory/src/base/`](base.md)
- [`packages/agent-factory/src/notify/`](notify.md)
- [`packages/agent-factory/src/plan/`](plan.md)
- [`packages/agent-factory/src/pool/`](pool.md)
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
| [`AGENT_TOOLS`](pi/agent-tools.ts.md#interface-AGENT_TOOLS) | constant | ×2 | ×2 |  | `packages/agent-factory/src/pi/agent-tools.ts:554-569` |
| [`ASSIGNMENT_ENV`](pi/thread-shell.ts.md#interface-ASSIGNMENT_ENV) | re-export | ×2 | ×2 | from packages/agent-factory/src/pi/thread-shell.ts | `packages/agent-factory/src/pi/agent-values.ts:21` |
| [`ASSIGNMENT_ENV`](pi/thread-shell.ts.md#interface-ASSIGNMENT_ENV) | constant | ×2 | ×2 | Set only in the environment of a factory agent's commands: the absolute path of the assignment file. | `packages/agent-factory/src/pi/thread-shell.ts:15` |
| [`AgentTool`](pi/agent-tools.ts.md#interface-AgentTool) | interface | ×2 | ×3 | `parameters`: a JSON schema of type object; `label` and `promptSnippet` serve Pi only. | `packages/agent-factory/src/pi/agent-tools.ts:69-77` |
| [`SUPERVISOR_AGENT_TOOLS`](pi/agent-tools.ts.md#interface-SUPERVISOR_AGENT_TOOLS) | constant | ×2 | ×2 |  | `packages/agent-factory/src/pi/agent-tools.ts:571` |
| [`AGENT_VALUE_NAMES`](pi/agent-values.ts.md#interface-AGENT_VALUE_NAMES) | constant | ×1 | ×1 | Every variable name an agent's tools or hooks read as an agent value. | `packages/agent-factory/src/pi/agent-values.ts:29-55` |
| [`AgentToolResult`](pi/agent-tools.ts.md#interface-AgentToolResult) | type | ×1 | ×2 |  | `packages/agent-factory/src/pi/agent-tools.ts:66` |
| [`OrchestrationDoneParams`](pi/reviewer-tool.ts.md#interface-OrchestrationDoneParams) | type | ×1 | ×1 |  | `packages/agent-factory/src/pi/reviewer-tool.ts:92` |
| [`agentValues`](pi/agent-values.ts.md#interface-agentValues) | function | ×1 | ×1 | Every current value, for the environment of a child process. | `packages/agent-factory/src/pi/agent-values.ts:95-99` |
| [`announceFactoryCallEnd`](pi/tool.ts.md#interface-announceFactoryCallEnd) | function | ×1 | ×1 | Tells the listeners that a factory tool call of the session `origin` ended. | `packages/agent-factory/src/pi/tool.ts:51-53` |
| [`borrowOwner`](pi/agent-values.ts.md#interface-borrowOwner) | function | ×1 | ×1 | Whom the calling reading agent works for, from its agent values; refused for any other caller. | `packages/agent-factory/src/pi/agent-values.ts:102-112` |
| [`isToolOfRole`](pi/agent-tools.ts.md#interface-isToolOfRole) | function | ×1 | ×1 | Whether `role`'s tool list (its factory tools and other tools) names `tool`; an unknown role names none. | `packages/agent-factory/src/pi/agent-tools.ts:574-578` |
| [`recordArchitecture`](pi/reviewer-tool.ts.md#interface-recordArchitecture) | function | ×1 | ×1 | `architect_done`'s effect: checks the decisions and that the plan's store `store` holds every contract named. | `packages/agent-factory/src/pi/reviewer-tool.ts:172-180` |
| [`recordOrchestration`](pi/reviewer-tool.ts.md#interface-recordOrchestration) | function | ×1 | ×1 | `orchestration_done`'s effect: checks the closing and adds its decisions as a fact of the wave's own contract; answers… | `packages/agent-factory/src/pi/reviewer-tool.ts:158-169` |
| [`retitleTask`](pi/task-session.ts.md#interface-retitleTask) | function | ×1 | ×1 | Sets the title of the task `taskId`: its record and, for a wave's task, the wave's `update` event. | `packages/agent-factory/src/pi/task-session.ts:166-178` |
| [`startEngineSessionDelivery`](pi/thread-supervisors.ts.md#interface-startEngineSessionDelivery) | function | ×1 | ×1 |  | `packages/agent-factory/src/pi/thread-supervisors.ts:143-189` |
| [`startNotifier`](pi/notifier.ts.md#interface-startNotifier) | function | ×1 | ×1 |  | `packages/agent-factory/src/pi/notifier.ts:92-332` |
| [`startThreadSupervisors`](pi/thread-supervisors.ts.md#interface-startThreadSupervisors) | function | ×1 | ×1 |  | `packages/agent-factory/src/pi/thread-supervisors.ts:133-141` |
| [`taskWave`](pi/task-session.ts.md#interface-taskWave) | function | ×1 | ×1 | The wave of the task `record` (null: none) and why the task's merge must not land now (`mergeRefusal`, null when it… | `packages/agent-factory/src/pi/task-session.ts:147-163` |

**`AGENT_TOOLS`** · `packages/agent-factory/src/pi/agent-tools.ts:554-569` · constant · ×2 files · ×2 uses

```ts
export const AGENT_TOOLS: readonly AgentTool[]
```

**`ASSIGNMENT_ENV`** · `packages/agent-factory/src/pi/agent-values.ts:21` · re-export · ×2 files · ×2 uses

Defined in [`packages/agent-factory/src/pi/thread-shell.ts`](pi/thread-shell.ts.md#interface-ASSIGNMENT_ENV)

**`ASSIGNMENT_ENV`** · `packages/agent-factory/src/pi/thread-shell.ts:15` · constant · ×2 files · ×2 uses

```ts
export const ASSIGNMENT_ENV
```

Set only in the environment of a factory agent's commands: the absolute path of the assignment file.

**`AgentTool`** · `packages/agent-factory/src/pi/agent-tools.ts:69-77` · interface · ×2 files · ×3 uses

```ts
export interface AgentTool
```

`parameters`: a JSON schema of type object; `label` and `promptSnippet` serve Pi only.

**`SUPERVISOR_AGENT_TOOLS`** · `packages/agent-factory/src/pi/agent-tools.ts:571` · constant · ×2 files · ×2 uses

```ts
export const SUPERVISOR_AGENT_TOOLS: readonly AgentTool[]
```

**`AGENT_VALUE_NAMES`** · `packages/agent-factory/src/pi/agent-values.ts:29-55` · constant · ×1 files · ×1 uses

```ts
export const AGENT_VALUE_NAMES: readonly string[]
```

Every variable name an agent's tools or hooks read as an agent value.

**`AgentToolResult`** · `packages/agent-factory/src/pi/agent-tools.ts:66` · type · ×1 files · ×2 uses

```ts
export type AgentToolResult
```

**`OrchestrationDoneParams`** · `packages/agent-factory/src/pi/reviewer-tool.ts:92` · type · ×1 files · ×1 uses

```ts
export type OrchestrationDoneParams
```

**`agentValues`** · `packages/agent-factory/src/pi/agent-values.ts:95-99` · function · ×1 files · ×1 uses

```ts
export function agentValues(): Record<string, string>
```

Every current value, for the environment of a child process.

**`announceFactoryCallEnd`** · `packages/agent-factory/src/pi/tool.ts:51-53` · function · ×1 files · ×1 uses

```ts
export function announceFactoryCallEnd(origin: string): void
```

Tells the listeners that a factory tool call of the session `origin` ended.

**`borrowOwner`** · `packages/agent-factory/src/pi/agent-values.ts:102-112` · function · ×1 files · ×1 uses

```ts
export function borrowOwner(): SlotOwner
```

Whom the calling reading agent works for, from its agent values; refused for any other caller.

**`isToolOfRole`** · `packages/agent-factory/src/pi/agent-tools.ts:574-578` · function · ×1 files · ×1 uses

```ts
export function isToolOfRole(role: string, tool: string): boolean
```

Whether `role`'s tool list (its factory tools and other tools) names `tool`; an unknown role names none.

**`recordArchitecture`** · `packages/agent-factory/src/pi/reviewer-tool.ts:172-180` · function · ×1 files · ×1 uses

```ts
export async function recordArchitecture(store: string, params: ArchitectDoneParams): Promise<{ decisions: WaveDecision[]; specifications: SpecificationContracts[] }>
```

`architect_done`'s effect: checks the decisions and that the plan's store `store` holds every contract named.

**`recordOrchestration`** · `packages/agent-factory/src/pi/reviewer-tool.ts:158-169` · function · ×1 files · ×1 uses

```ts
export async function recordOrchestration(params: OrchestrationDoneParams, ids: { wave: string; plan: string }): Promise<OrchestrationClosing>
```

`orchestration_done`'s effect: checks the closing and adds its decisions as a fact of the wave's own contract; answers
the closing. Throws `invalid` for a blank summary, an entry without a valid audience or an incomplete decision.

**`retitleTask`** · `packages/agent-factory/src/pi/task-session.ts:166-178` · function · ×1 files · ×1 uses

```ts
export async function retitleTask(taskId: string, title: string): Promise<void>
```

Sets the title of the task `taskId`: its record and, for a wave's task, the wave's `update` event.

**`startEngineSessionDelivery`** · `packages/agent-factory/src/pi/thread-supervisors.ts:143-189` · function · ×1 files · ×1 uses

```ts
export function startEngineSessionDelivery({ engine, onError }: EngineSessionDeliveryOptions): { stop(): Promise<void> }
```

**`startNotifier`** · `packages/agent-factory/src/pi/notifier.ts:92-332` · function · ×1 files · ×1 uses

```ts
export function startNotifier(options: NotifierOptions): Notifier
```

**`startThreadSupervisors`** · `packages/agent-factory/src/pi/thread-supervisors.ts:133-141` · function · ×1 files · ×1 uses

```ts
export function startThreadSupervisors({ wake, onError }: ThreadSupervisorsOptions): { stop(): Promise<void> }
```

**`taskWave`** · `packages/agent-factory/src/pi/task-session.ts:147-163` · function · ×1 files · ×1 uses

```ts
export async function taskWave(record: TaskRecord): Promise<{ id: string; mergeRefusal: string | null; testFiles: string[]; key: string | null; plan: string | null } | null>
```

The wave of the task `record` (null: none) and why the task's merge must not land now
(`mergeRefusal`, null when it may; invariant 2): a task of a wave whose review began (`reviewBegan`) would bring commits
onto the wave's central branch that its gates and reviewer never saw, or that are lost once it merged. The plugin asks right before a task merges, so
no path (an action, a `/factory` command typed into the session, a resume) gets past it. A task outside a wave
merges as before. `testFiles`: the test files the wave's task names now, read at every call so a `tasks.update`
holds for the next round. `key` (null when the wave lists no such task) and `plan` name the task's gate runs and merge
in the run facts.
