# `packages/agent-factory/src/actions`

Defines the agent factory's commands and the tools through which agents call them and do their work.

An action is one command of the factory, such as starting a task or landing a plan. The command line, the agents' tool and other programs such as gigachad's backend all call actions here, so a command's parameters, help text, execution and the card shown to people are declared once. The work itself is done by the factory's domains (tasks, waves of tasks, plans, workspaces); an action checks the parameters, hands over and shapes the answer. The directory also holds what agent sessions get on top of the commands: the table of tools an agent thread may use, and the delivery of notices to the sessions that supervise work.

A call names an action and passes JSON to the dispatcher in `namespaces.ts`, which checks the parameters, runs the action and returns plain JSON or fails with the factory's own error type. For agents, `factory-tool.ts` sits in front: it offers the actions of the agent's role, lets a wave's orchestrator read any wave and act on its own alone, turns the result into text and a card, and, when the call has a session, logs decisions: each retry, cancellation or change of a task, wave or contract and each message to an orchestrator, but a message to a task or tasks added to a wave only when they answer a question or a block. A thread's tool call runs a tool of `agent-tools.ts`, whose `factory` tool goes through `factory-call.ts` into a fresh process of the command line. Long work such as gate proofs, workspace landings and reviews goes on in the background after the call has answered. The action modules build the notices of ended gate proofs, scouts, architect turns, planner runs and after-landing commands, which `notifier.ts` fetches through `actions-notices.ts`, for the Pi plugin or, through `thread-supervisors.ts`, for the factory's tool server; the end of a workspace landing or review makes no notice. A caller that gets none can block on the wait action in `actions-tasks.ts`, which watches tasks, waves, gate proofs and workspaces.

## Boundaries

- Of the action modules, only `namespaces.ts` and tests import the `actions-*.ts` files; the help and notices modules get the action table and the notices handed in, so none imports back
- No module here imports a Pi package or `src/pi/`: the Pi plugin and the tool server import from here
- The Pi plugin must not import `factory-tool.ts` or `namespaces.ts` at run time: it reads the tool's description and schema from the command line
- An action without a view is never offered to an agent: the brainstorm actions that run in the user's name, the access grants and the notices stay without one. A view alone offers nothing: `config.write` has one, but no role lists it

## Where to change

- Add a new group of actions: `packages/agent-factory/src/actions/action.ts`, `packages/agent-factory/src/actions/namespaces.ts`
- Add or change a tool that agent threads get: `packages/agent-factory/src/actions/agent-tools.ts`
- Change which questions the supervisor must take to the owner: `packages/agent-factory/src/actions/actions-decisions.ts`
- Change how a caller waits for tasks, waves, proofs or workspaces to finish: `packages/agent-factory/src/actions/actions-tasks.ts`
- Change how notices reach a supervisor, in Pi or as an engine thread: `packages/agent-factory/src/actions/notifier.ts`, `packages/agent-factory/src/actions/thread-supervisors.ts`
- Change how parameters are checked or how a wrong one is reported: `packages/agent-factory/src/actions/namespaces.ts`

## Parent

- [`packages/agent-factory/src/`](../src.md)

## Contents

| Name                                                        | Description |
| ----------------------------------------------------------- | --- |
| [`action.ts`](actions/action.ts.md)                         | Defines what a factory action is, plus the parameter schemas, helpers and help text all actions share |
| [`actions-brainstorm.ts`](actions/actions-brainstorm.ts.md) | Actions to read, edit and open a repository's brainstorm: its ideas, questions, decisions, plans and specifications |
| [`actions-contexts.ts`](actions/actions-contexts.ts.md)     | Action that shows what an agent was given at each launch: its first context, part by part, and its cache share |
| [`actions-contracts.ts`](actions/actions-contracts.ts.md)   | Action that changes one part of a plan's contract and tells the waves that work by it |
| [`actions-decisions.ts`](actions/actions-decisions.ts.md)   | Actions to list a session's decisions and to record one the supervisor took on the owner's behalf |
| [`actions-explainers.ts`](actions/actions-explainers.ts.md) | The explainers namespace: `explainers.wake`, `explainers.cleanUp` and `explainers.get` over the explainer of a… |
| [`actions-gates.ts`](actions/actions-gates.ts.md)           | Action that runs a branch's merge checks in the background, and the notice of how that run ended |
| [`actions-grants.ts`](actions/actions-grants.ts.md)         | Command-line actions that let a chat thread outside the factory act as its supervisor, by issuing access grants |
| [`actions-graph.ts`](actions/actions-graph.ts.md)           | The graph namespace (contracts graph-action and graph-agents), the graph of waves of a repository's open plans:… |
| [`actions-help.ts`](actions/actions-help.ts.md)             | Action that explains the factory's actions: a one-line list of all of them, or one in full |
| [`actions-insights.ts`](actions/actions-insights.ts.md)     | Action that answers aggregated figures of the factory's waves: cost, time, outliers, failures and trends |
| [`actions-map.ts`](actions/actions-map.ts.md)               | Action that previews which parts of a repository's map an agent role gets, with token estimates |
| [`actions-notices.ts`](actions/actions-notices.ts.md)       | Actions with which the Pi plugin fetches the notices due to a session and gives back the undelivered ones |
| [`actions-planner.ts`](actions/actions-planner.ts.md)       | The planner namespace (contract planner-run): `planner.start` runs the optional planner of a repository in the… |
| [`actions-plans.ts`](actions/actions-plans.ts.md)           | Actions to start approved plans, land a finished one, read its state and cost report, and settle its open points |
| [`actions-release.ts`](actions/actions-release.ts.md)       | Actions to check whether the factory's own installed release is out of date and to promote a newer one |
| [`actions-scouts.ts`](actions/actions-scouts.ts.md)         | Actions to send a read-only scout that answers a question about the code, and to read its report |
| [`actions-settings.ts`](actions/actions-settings.ts.md)     | Actions for setting the factory up: allowed models, registered repositories, branches, settings and factory.yaml |
| [`actions-tasks.ts`](actions/actions-tasks.ts.md)           | Actions on single coding tasks: list, inspect, start, message, retry, change, cancel, remove and wait for them |
| [`actions-test-kit.ts`](actions/actions-test-kit.ts.md)     | Test helpers that start and read tasks and waves through actions, or stand in for the process running a task |
| [`actions-waves.ts`](actions/actions-waves.ts.md)           | Actions on waves, groups of tasks built on one branch: declare, extend, inspect, retry, change, message, cancel |
| [`actions-workspaces.ts`](actions/actions-workspaces.ts.md) | Actions on workspaces, long-lived worktrees outside agents work in: open, sync, review, land, rename, release |
| [`agent-tools.ts`](actions/agent-tools.ts.md)               | The agent tool table: every factory tool an engine thread may get, Pi-free, by name. The tool server… |
| [`brainstorm-session.ts`](actions/brainstorm-session.ts.md) | The repository's brainstorm inside a factory session: a Pi session that holds no task and whose origin (session id) is… |
| [`calling-agent.ts`](actions/calling-agent.ts.md)           | Who calls a graph action and which brainstorm the call is about (contract graph-agents), from the agent values or the… |
| [`factory-call.ts`](actions/factory-call.ts.md)             | The calls behind the `factory` tool, Pi-free: every core action for an agent, one tool call per action.… |
| [`factory-tool.ts`](actions/factory-tool.ts.md)             | Builds the one `factory` tool agents call: its description, its schema and the text and card of each answer |
| [`git-tool.ts`](actions/git-tool.ts.md)                     | A scout's read-only `git` tool: runs `git &lt;args>` without a shell, for the history the read tools cannot see. |
| [`map-tools.ts`](actions/map-tools.ts.md)                   | The map tools of every agent over the `repo-map` package: `map_read` and `map_write`. |
| [`namespaces.ts`](actions/namespaces.ts.md)                 | Collects all factory actions into one table and runs any of them by name after checking its parameters |
| [`notifier.ts`](actions/notifier.ts.md)                     | Watches for news of background factory work and delivers it as notices into the session that supervises it. |
| [`scout-tool.ts`](actions/scout-tool.ts.md)                 | The `scout` tool for supervisor sessions and factory agents: `scouts.start` with the caller's choice to wait. |
| [`thread-supervisors.ts`](actions/thread-supervisors.ts.md) | Delivers factory notices to engine threads from outside their Pi process, as context added to the thread |

## Entry points

- [`packages/agent-factory/src/actions/factory-tool.ts`](actions/factory-tool.ts.md) — The `factory` tool call of the supervisor and of every agent role with factory actions, such as coder or orchestrator
- [`packages/agent-factory/src/actions/namespaces.ts`](actions/namespaces.ts.md) — Every factory action, called by name with JSON parameters

## Imports from

- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/agents/`](agents.md)
- [`packages/agent-factory/src/base/`](base.md)
- [`packages/agent-factory/src/central-worktree/`](central-worktree.md)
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
- [`packages/agent-factory/src/pi/`](pi.md)
- [`packages/agent-factory/src/plan/`](plan.md)
- [`packages/agent-factory/src/scenarios/`](scenarios.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`callAction`](actions/namespaces.ts.md#interface-callAction) | function | ×5 | ×6 | Runs the action `name` with `params` (`CallOptions`). Resolves with plain JSON, rejects with a `FactoryError`. | `packages/agent-factory/src/actions/namespaces.ts:135` |
| [`toolError`](actions/factory-call.ts.md#interface-toolError) | constant | ×5 | ×6 |  | `packages/agent-factory/src/actions/factory-call.ts:28` |
| [`ScoutTracker`](actions/scout-tool.ts.md#interface-ScoutTracker) | interface | ×4 | ×4 |  | `packages/agent-factory/src/actions/scout-tool.ts:68-77` |
| [`toolText`](actions/factory-call.ts.md#interface-toolText) | constant | ×4 | ×5 | A Pi tool's text result, and its error form. | `packages/agent-factory/src/actions/factory-call.ts:27` |
| [`ACTIONS`](actions/namespaces.ts.md#interface-ACTIONS) | constant | ×2 | ×6 | Every namespace's actions, in the namespaces' order. Two namespaces naming one action fail on load. | `packages/agent-factory/src/actions/namespaces.ts:81-89` |
| [`AGENT_TOOLS`](actions/agent-tools.ts.md#interface-AGENT_TOOLS) | constant | ×2 | ×2 |  | `packages/agent-factory/src/actions/agent-tools.ts:601-617` |
| [`AgentTool`](actions/agent-tools.ts.md#interface-AgentTool) | interface | ×2 | ×4 | `parameters`: a JSON schema of type object; `label` and `promptSnippet` serve Pi only. `listingFor` and `inOrder` serve… | `packages/agent-factory/src/actions/agent-tools.ts:84-94` |
| [`SUPERVISOR_AGENT_TOOLS`](actions/agent-tools.ts.md#interface-SUPERVISOR_AGENT_TOOLS) | constant | ×2 | ×2 |  | `packages/agent-factory/src/actions/agent-tools.ts:619` |
| [`actionView`](actions/factory-tool.ts.md#interface-actionView) | function | ×2 | ×3 | The card of `name`'s result from its view, and the agent's text of it; with a cause (`decisions.ts`) the card is a… | `packages/agent-factory/src/actions/factory-tool.ts:149-164` |
| [`callFactoryTool`](actions/factory-tool.ts.md#interface-callFactoryTool) | function | ×2 | ×2 | Runs one `factory` tool call: `result` the full view, `card` and `text` its view (`actionView`). An action the agent is… | `packages/agent-factory/src/actions/factory-tool.ts:91-103` |
| [`factoryCall`](actions/factory-call.ts.md#interface-factoryCall) | function | ×2 | ×7 | Runs one core action in the own CLI (`--call`); throws the core's `FactoryError`. | `packages/agent-factory/src/actions/factory-call.ts:85-89` |
| [`isTaskSession`](actions/factory-call.ts.md#interface-isTaskSession) | function | ×2 | ×2 | Whether the tool runs in a factory task's session: Pi started by the runner, or a session branch holding a… | `packages/agent-factory/src/actions/factory-call.ts:92-96` |
| [`primaryOf`](actions/action.ts.md#interface-primaryOf) | function | ×2 | ×2 | The primary checkout of the repository `repo` is in. | `packages/agent-factory/src/actions/action.ts:182-189` |
| [`startNotifier`](actions/notifier.ts.md#interface-startNotifier) | function | ×2 | ×2 |  | `packages/agent-factory/src/actions/notifier.ts:106-422` |
| [`toolFailureLine`](actions/factory-call.ts.md#interface-toolFailureLine) | constant | ×2 | ×2 | The agent's line for a failure of a factory tool call. | `packages/agent-factory/src/actions/factory-call.ts:38` |
| [`ActionName`](actions/namespaces.ts.md#interface-ActionName) | type | ×1 | ×0 | The name of an action of a namespace in `NAMESPACES`. | `packages/agent-factory/src/actions/namespaces.ts:73` |
| [`ActionResult`](actions/namespaces.ts.md#interface-ActionResult) | type | ×1 | ×0 | What the action `N` answers. | `packages/agent-factory/src/actions/namespaces.ts:78` |
| [`ActionSpec`](actions/action.ts.md#interface-ActionSpec) | interface | ×1 | ×0 | What an action's JSON holds. | `packages/agent-factory/src/actions/action.ts:46-54` |
| [`AgentToolResult`](actions/agent-tools.ts.md#interface-AgentToolResult) | type | ×1 | ×2 |  | `packages/agent-factory/src/actions/agent-tools.ts:76` |
| [`BRAINSTORM_DIFF`](actions/brainstorm-session.ts.md#interface-BRAINSTORM_DIFF) | constant | ×1 | ×1 |  | `packages/agent-factory/src/actions/brainstorm-session.ts:42` |
| [`CallOptions`](actions/namespaces.ts.md#interface-CallOptions) | interface | ×1 | ×0 | `cwd`: where relative `repo` params start. `signal`: aborts a `tasks.start` before its runner is spawned. `env`: the… | `packages/agent-factory/src/actions/namespaces.ts:97-103` |
| [`FACTORY_TOOL_NAME`](actions/factory-call.ts.md#interface-FACTORY_TOOL_NAME) | constant | ×1 | ×1 |  | `packages/agent-factory/src/actions/factory-call.ts:30` |
| [`KeyedWake`](actions/thread-supervisors.ts.md#interface-KeyedWake) | type | ×1 | ×1 | `key`: given for a pool message only. A repeated wake with the key of an earlier one adds nothing to the session. | `packages/agent-factory/src/actions/thread-supervisors.ts:59` |
| [`MAP_TOOL_SPECS`](actions/map-tools.ts.md#interface-MAP_TOOL_SPECS) | constant | ×1 | ×2 | The map tools on a full context, Pi-free: the agent tool table (`agent-tools.ts`) serves them too. | `packages/agent-factory/src/actions/map-tools.ts:312-333` |
| [`MapTool`](actions/map-tools.ts.md#interface-MapTool) | type | ×1 | ×1 |  | `packages/agent-factory/src/actions/map-tools.ts:82` |
| [`MapToolContext`](actions/map-tools.ts.md#interface-MapToolContext) | type | ×1 | ×2 | `writes`: the only directories `map_write` may write (a scout's); `scoutDir`: where its writes are recorded. | `packages/agent-factory/src/actions/map-tools.ts:61` |
| [`MapToolName`](actions/map-tools.ts.md#interface-MapToolName) | type | ×1 | ×3 |  | `packages/agent-factory/src/actions/map-tools.ts:52` |
| [`MessageReactions`](actions/thread-supervisors.ts.md#interface-MessageReactions) | interface | ×1 | ×1 |  | `packages/agent-factory/src/actions/thread-supervisors.ts:77-81` |
| [`Notifier`](actions/notifier.ts.md#interface-Notifier) | interface | ×1 | ×1 |  | `packages/agent-factory/src/actions/notifier.ts:77-85` |
| [`SCOUT_TOOL_DESCRIPTION`](actions/scout-tool.ts.md#interface-SCOUT_TOOL_DESCRIPTION) | constant | ×1 | ×1 |  | `packages/agent-factory/src/actions/scout-tool.ts:24-31` |
| [`SCOUT_TOOL_NAME`](actions/scout-tool.ts.md#interface-SCOUT_TOOL_NAME) | constant | ×1 | ×1 |  | `packages/agent-factory/src/actions/scout-tool.ts:20` |
| [`SUPERVISOR_MAP_READ`](actions/map-tools.ts.md#interface-SUPERVISOR_MAP_READ) | constant | ×1 | ×1 | A supervisor session's read-only `map_read`: no plan, so nothing is logged. | `packages/agent-factory/src/actions/map-tools.ts:336` |
| [`agentActions`](actions/action.ts.md#interface-agentActions) | function | ×1 | ×1 | The action list, one line per action: `name {params} - summary`. With `name`: that action's summary and every param in… | `packages/agent-factory/src/actions/action.ts:234-241` |
| [`announceFactoryCallEnd`](actions/factory-call.ts.md#interface-announceFactoryCallEnd) | function | ×1 | ×1 | Tells the listeners that a factory tool call of the session `origin` ended. | `packages/agent-factory/src/actions/factory-call.ts:49-51` |
| [`brainstormDiffMessage`](actions/brainstorm-session.ts.md#interface-brainstormDiffMessage) | function | ×1 | ×1 | The marked brainstorm's turn diff for its supervisor. | `packages/agent-factory/src/actions/brainstorm-session.ts:243-255` |
| [`callFactoryToolChild`](actions/factory-call.ts.md#interface-callFactoryToolChild) | function | ×1 | ×1 | Runs one factory tool call (`{action, ...}`) in the own CLI; its failure throws a `ToolCallFailure`, a CLI that cannot… | `packages/agent-factory/src/actions/factory-call.ts:56-66` |
| [`cliJsonSync`](actions/factory-call.ts.md#interface-cliJsonSync) | function | ×1 | ×1 | Runs the own CLI with `args` once and answers the JSON it prints: the registration-time reads of the actions' specs. | `packages/agent-factory/src/actions/factory-call.ts:76-82` |
| [`createScoutTracker`](actions/scout-tool.ts.md#interface-createScoutTracker) | function | ×1 | ×1 |  | `packages/agent-factory/src/actions/scout-tool.ts:94-159` |
| [`factoryToolDescription`](actions/factory-tool.ts.md#interface-factoryToolDescription) | function | ×1 | ×1 | The opening sentence, the blurb of each namespace offering an action (namespaces' order), how answers work. | `packages/agent-factory/src/actions/factory-tool.ts:24-33` |
| [`factoryToolParameters`](actions/factory-tool.ts.md#interface-factoryToolParameters) | function | ×1 | ×1 | `action` and every param key of `actions` once, described by `PARAM_DESCRIPTIONS` else its first action. Keys whose… | `packages/agent-factory/src/actions/factory-tool.ts:64-82` |
| [`factoryView`](actions/factory-call.ts.md#interface-factoryView) | function | ×1 | ×1 | The card and the agent's text of `action`'s `result`, rendered by the own CLI (`--view`); throws as… | `packages/agent-factory/src/actions/factory-call.ts:69-73` |
| [`hasView`](actions/factory-tool.ts.md#interface-hasView) | function | ×1 | ×1 | Whether an agent may call `name`: it has a view. | `packages/agent-factory/src/actions/factory-tool.ts:39-41` |
| [`isToolOfRole`](actions/agent-tools.ts.md#interface-isToolOfRole) | function | ×1 | ×1 | Whether `role`'s tool list (its factory tools and other tools) names `tool`, or a thread of it may hold `tool` from an… | `packages/agent-factory/src/actions/agent-tools.ts:633-639` |
| [`mapLocation`](actions/map-tools.ts.md#interface-mapLocation) | function | ×1 | ×1 |  | `packages/agent-factory/src/actions/map-tools.ts:63-65` |
| [`offeredActions`](actions/factory-tool.ts.md#interface-offeredActions) | function | ×1 | ×1 | The actions the `factory` tool offers `role`: its callable ones, the supervisor's but the repair actions and… | `packages/agent-factory/src/actions/factory-tool.ts:53-56` |
| [`scoutStartSchema`](actions/scout-tool.ts.md#interface-scoutStartSchema) | constant | ×1 | ×1 | The `scouts.start` action's own schema (closed, its required keys), read from the checkout's CLI. | `packages/agent-factory/src/actions/scout-tool.ts:164` |
| [`startEngineSessionDelivery`](actions/thread-supervisors.ts.md#interface-startEngineSessionDelivery) | function | ×1 | ×1 |  | `packages/agent-factory/src/actions/thread-supervisors.ts:257-297` |
| [`startMessageReactions`](actions/thread-supervisors.ts.md#interface-startMessageReactions) | function | ×1 | ×1 | `stop` waits for a running look. | `packages/agent-factory/src/actions/thread-supervisors.ts:199-255` |
| [`startThreadSupervisors`](actions/thread-supervisors.ts.md#interface-startThreadSupervisors) | function | ×1 | ×1 |  | `packages/agent-factory/src/actions/thread-supervisors.ts:185-193` |
| [`supervisorBrainstormTool`](actions/brainstorm-session.ts.md#interface-supervisorBrainstormTool) | function | ×1 | ×1 | The supervisor's brainstorm tool of `brainstorm` for session `origin`, with its plan approval. | `packages/agent-factory/src/actions/brainstorm-session.ts:98-101` |
| [`taskMapContext`](actions/map-tools.ts.md#interface-taskMapContext) | function | ×1 | ×1 | The map context of a task's coder, whose pi session `session` works in the worktree `cwd`. | `packages/agent-factory/src/actions/map-tools.ts:73-76` |
| [`toolRole`](actions/factory-call.ts.md#interface-toolRole) | function | ×1 | ×2 | The caller's role: the one the agent values assign, else coder in a session holding a task, else the supervisor. | `packages/agent-factory/src/actions/factory-call.ts:99-103` |
| [`wakeOrigin`](actions/thread-supervisors.ts.md#interface-wakeOrigin) | constant | ×1 | ×1 | What the tool server's process adds to a wake it gives the engine itself. | `packages/agent-factory/src/actions/thread-supervisors.ts:84` |

**`callAction`** · `packages/agent-factory/src/actions/namespaces.ts:135` · function · ×5 files · ×6 uses

```ts
export async function callAction<N extends ActionName>(name: N, params?: unknown, options?: CallOptions): Promise<ActionResult<N>>
```

Runs the action `name` with `params` (`CallOptions`). Resolves with plain JSON, rejects with a `FactoryError`.

**`toolError`** · `packages/agent-factory/src/actions/factory-call.ts:28` · constant · ×5 files · ×6 uses

```ts
export const toolError
```

**`ScoutTracker`** · `packages/agent-factory/src/actions/scout-tool.ts:68-77` · interface · ×4 files · ×4 uses

```ts
export interface ScoutTracker
```

**`toolText`** · `packages/agent-factory/src/actions/factory-call.ts:27` · constant · ×4 files · ×5 uses

```ts
export const toolText
```

A Pi tool's text result, and its error form.

**`ACTIONS`** · `packages/agent-factory/src/actions/namespaces.ts:81-89` · constant · ×2 files · ×6 uses

```ts
export const ACTIONS
```

Every namespace's actions, in the namespaces' order. Two namespaces naming one action fail on load.

**`AGENT_TOOLS`** · `packages/agent-factory/src/actions/agent-tools.ts:601-617` · constant · ×2 files · ×2 uses

```ts
export const AGENT_TOOLS: readonly AgentTool[]
```

**`AgentTool`** · `packages/agent-factory/src/actions/agent-tools.ts:84-94` · interface · ×2 files · ×4 uses

```ts
export interface AgentTool
```

`parameters`: a JSON schema of type object; `label` and `promptSnippet` serve Pi only. `listingFor` and `inOrder`
serve the tool server only (`harness-bridge/tools`); `session` is undefined when no thread asks.

**`SUPERVISOR_AGENT_TOOLS`** · `packages/agent-factory/src/actions/agent-tools.ts:619` · constant · ×2 files · ×2 uses

```ts
export const SUPERVISOR_AGENT_TOOLS: readonly AgentTool[]
```

**`actionView`** · `packages/agent-factory/src/actions/factory-tool.ts:149-164` · function · ×2 files · ×3 uses

```ts
export function actionView(name: string, params: unknown, result: unknown, cause: Cause | null = null): { card: FactoryCard; text: string }
```

The card of `name`'s result from its view, and the agent's text of it; with a cause (`decisions.ts`) the
card is a decision, answering the notice key the cause names. A view that fails is a receipt, never a failure.

**`callFactoryTool`** · `packages/agent-factory/src/actions/factory-tool.ts:91-103` · function · ×2 files · ×2 uses

```ts
export async function callFactoryTool(params: unknown, role: ToolRole, options: ToolCallOptions): Promise<{ text: string; result: unknown; card: FactoryCard }>
```

Runs one `factory` tool call: `result` the full view, `card` and `text` its view (`actionView`). An action the agent
is not offered (a timeline, one its role does not declare) is as unknown as a made-up one.

**`factoryCall`** · `packages/agent-factory/src/actions/factory-call.ts:85-89` · function · ×2 files · ×7 uses

```ts
export async function factoryCall<N extends ActionName>(action: N, params: Record<string, unknown>, options: { cwd: string; origin?: string; signal?: AbortSignal }): Promise<ActionResult<N>>
```

Runs one core action in the own CLI (`--call`); throws the core's `FactoryError`.

**`isTaskSession`** · `packages/agent-factory/src/actions/factory-call.ts:92-96` · function · ×2 files · ×2 uses

```ts
export function isTaskSession(branch: Iterable<{ type: string }>): boolean
```

Whether the tool runs in a factory task's session: Pi started by the runner, or a session branch holding a `factory-task` entry.

**`primaryOf`** · `packages/agent-factory/src/actions/action.ts:182-189` · function · ×2 files · ×2 uses

```ts
export async function primaryOf(repo: string, cwd: string | undefined): Promise<string>
```

The primary checkout of the repository `repo` is in.

**`startNotifier`** · `packages/agent-factory/src/actions/notifier.ts:106-422` · function · ×2 files · ×2 uses

```ts
export function startNotifier(options: NotifierOptions): Notifier
```

**`toolFailureLine`** · `packages/agent-factory/src/actions/factory-call.ts:38` · constant · ×2 files · ×2 uses

```ts
export const toolFailureLine
```

The agent's line for a failure of a factory tool call.

**`ActionName`** · `packages/agent-factory/src/actions/namespaces.ts:73` · type · ×1 files · ×0 uses

```ts
export type ActionName
```

The name of an action of a namespace in `NAMESPACES`.

**`ActionResult`** · `packages/agent-factory/src/actions/namespaces.ts:78` · type · ×1 files · ×0 uses

```ts
export type ActionResult<N extends ActionName>
```

What the action `N` answers.

**`ActionSpec`** · `packages/agent-factory/src/actions/action.ts:46-54` · interface · ×1 files · ×0 uses

```ts
export interface ActionSpec
```

What an action's JSON holds.

**`AgentToolResult`** · `packages/agent-factory/src/actions/agent-tools.ts:76` · type · ×1 files · ×2 uses

```ts
export type AgentToolResult
```

**`BRAINSTORM_DIFF`** · `packages/agent-factory/src/actions/brainstorm-session.ts:42` · constant · ×1 files · ×1 uses

```ts
export const BRAINSTORM_DIFF
```

**`CallOptions`** · `packages/agent-factory/src/actions/namespaces.ts:97-103` · interface · ×1 files · ×0 uses

```ts
export interface CallOptions
```

`cwd`: where relative `repo` params start. `signal`: aborts a `tasks.start` before its runner is spawned. `env`: the
environment of every runner the action starts (default `process.env`). `origin`: the calling Pi session's id
(`tasks.start` and `waves.start` record it); the CLI gives none. `sender`: who a message to a task is from, the
supervisor unless the orchestrator's `factory` tool calls.

**`FACTORY_TOOL_NAME`** · `packages/agent-factory/src/actions/factory-call.ts:30` · constant · ×1 files · ×1 uses

```ts
export const FACTORY_TOOL_NAME
```

**`KeyedWake`** · `packages/agent-factory/src/actions/thread-supervisors.ts:59` · type · ×1 files · ×1 uses

```ts
export type KeyedWake
```

`key`: given for a pool message only. A repeated wake with the key of an earlier one adds nothing to the session.

**`MAP_TOOL_SPECS`** · `packages/agent-factory/src/actions/map-tools.ts:312-333` · constant · ×1 files · ×2 uses

```ts
export const MAP_TOOL_SPECS
```

The map tools on a full context, Pi-free: the agent tool table (`agent-tools.ts`) serves them too.

**`MapTool`** · `packages/agent-factory/src/actions/map-tools.ts:82` · type · ×1 files · ×1 uses

```ts
export type MapTool<Params, Context>
```

**`MapToolContext`** · `packages/agent-factory/src/actions/map-tools.ts:61` · type · ×1 files · ×2 uses

```ts
export type MapToolContext
```

`writes`: the only directories `map_write` may write (a scout's); `scoutDir`: where its writes are recorded.

**`MapToolName`** · `packages/agent-factory/src/actions/map-tools.ts:52` · type · ×1 files · ×3 uses

```ts
export type MapToolName
```

**`MessageReactions`** · `packages/agent-factory/src/actions/thread-supervisors.ts:77-81` · interface · ×1 files · ×1 uses

```ts
export interface MessageReactions
```

**`Notifier`** · `packages/agent-factory/src/actions/notifier.ts:77-85` · interface · ×1 files · ×1 uses

```ts
export interface Notifier
```

**`SCOUT_TOOL_DESCRIPTION`** · `packages/agent-factory/src/actions/scout-tool.ts:24-31` · constant · ×1 files · ×1 uses

```ts
export const SCOUT_TOOL_DESCRIPTION
```

**`SCOUT_TOOL_NAME`** · `packages/agent-factory/src/actions/scout-tool.ts:20` · constant · ×1 files · ×1 uses

```ts
export const SCOUT_TOOL_NAME
```

**`SUPERVISOR_MAP_READ`** · `packages/agent-factory/src/actions/map-tools.ts:336` · constant · ×1 files · ×1 uses

```ts
export const SUPERVISOR_MAP_READ: MapTool<ReadParams, MapLocation>
```

A supervisor session's read-only `map_read`: no plan, so nothing is logged.

**`agentActions`** · `packages/agent-factory/src/actions/action.ts:234-241` · function · ×1 files · ×1 uses

```ts
export function agentActions(actions: Readonly<Record<string, ActionSpec>>, name?: string): string
```

The action list, one line per action: `name {params} - summary`. With `name`: that action's summary and every param
in full (type, bounds, description, nested fields), then its `help` text.

**`announceFactoryCallEnd`** · `packages/agent-factory/src/actions/factory-call.ts:49-51` · function · ×1 files · ×1 uses

```ts
export function announceFactoryCallEnd(origin: string): void
```

Tells the listeners that a factory tool call of the session `origin` ended.

**`brainstormDiffMessage`** · `packages/agent-factory/src/actions/brainstorm-session.ts:243-255` · function · ×1 files · ×1 uses

```ts
export async function brainstormDiffMessage(origin: string, branch: Iterable<BranchEntry>)
```

The marked brainstorm's turn diff for its supervisor.

**`callFactoryToolChild`** · `packages/agent-factory/src/actions/factory-call.ts:56-66` · function · ×1 files · ×1 uses

```ts
export async function callFactoryToolChild(call: FactoryToolCall): Promise<{ text: string; result: unknown; card: FactoryCard }>
```

Runs one factory tool call (`{action, ...}`) in the own CLI; its failure throws a `ToolCallFailure`, a CLI that cannot run a `FactoryError`.

**`cliJsonSync`** · `packages/agent-factory/src/actions/factory-call.ts:76-82` · function · ×1 files · ×1 uses

```ts
export function cliJsonSync<Answer extends object>(args: string[], env: Record<string, string | undefined>): Answer
```

Runs the own CLI with `args` once and answers the JSON it prints: the registration-time reads of the actions' specs.

**`createScoutTracker`** · `packages/agent-factory/src/actions/scout-tool.ts:94-159` · function · ×1 files · ×1 uses

```ts
export function createScoutTracker(options: ScoutToolOptions): ScoutTracker
```

**`factoryToolDescription`** · `packages/agent-factory/src/actions/factory-tool.ts:24-33` · function · ×1 files · ×1 uses

```ts
export function factoryToolDescription(actions: readonly ActionName[]): string
```

The opening sentence, the blurb of each namespace offering an action (namespaces' order), how answers work.

**`factoryToolParameters`** · `packages/agent-factory/src/actions/factory-tool.ts:64-82` · function · ×1 files · ×1 uses

```ts
export function factoryToolParameters(actions: readonly ActionName[]): { type: "object"; required: ["action"]; properties: Record<string, JsonSchema> }
```

`action` and every param key of `actions` once, described by `PARAM_DESCRIPTIONS` else its first action. Keys whose
shapes differ become `anyOf` the distinct shapes, so every action's arguments pass; the core checks each call exactly.

**`factoryView`** · `packages/agent-factory/src/actions/factory-call.ts:69-73` · function · ×1 files · ×1 uses

```ts
export async function factoryView(action: string, params: unknown, result: unknown, cwd: string): Promise<{ card: FactoryCard; text: string }>
```

The card and the agent's text of `action`'s `result`, rendered by the own CLI (`--view`); throws as `callFactoryToolChild`.

**`hasView`** · `packages/agent-factory/src/actions/factory-tool.ts:39-41` · function · ×1 files · ×1 uses

```ts
export function hasView(name: string): boolean
```

Whether an agent may call `name`: it has a view.

**`isToolOfRole`** · `packages/agent-factory/src/actions/agent-tools.ts:633-639` · function · ×1 files · ×1 uses

```ts
export function isToolOfRole(role: string, tool: string): boolean
```

Whether `role`'s tool list (its factory tools and other tools) names `tool`, or a thread of it may hold `tool` from an
older release; an unknown role names none.

**`mapLocation`** · `packages/agent-factory/src/actions/map-tools.ts:63-65` · function · ×1 files · ×1 uses

```ts
export async function mapLocation(cwd: string, commit: string): Promise<MapLocation>
```

**`offeredActions`** · `packages/agent-factory/src/actions/factory-tool.ts:53-56` · function · ×1 files · ×1 uses

```ts
export function offeredActions(role: ToolRole): ActionName[]
```

The actions the `factory` tool offers `role`: its callable ones, the supervisor's but the repair actions and `SUPERVISOR_UNLISTED`.

**`scoutStartSchema`** · `packages/agent-factory/src/actions/scout-tool.ts:164` · constant · ×1 files · ×1 uses

```ts
export const scoutStartSchema
```

The `scouts.start` action's own schema (closed, its required keys), read from the checkout's CLI.

**`startEngineSessionDelivery`** · `packages/agent-factory/src/actions/thread-supervisors.ts:257-297` · function · ×1 files · ×1 uses

```ts
export function startEngineSessionDelivery({ engine, onError }: EngineSessionDeliveryOptions): { stop(): Promise<void> }
```

**`startMessageReactions`** · `packages/agent-factory/src/actions/thread-supervisors.ts:199-255` · function · ×1 files · ×1 uses

```ts
export function startMessageReactions({ onError, graceMs = MESSAGE_GRACE_MS }: MessageReactionsOptions): MessageReactions
```

`stop` waits for a running look.

**`startThreadSupervisors`** · `packages/agent-factory/src/actions/thread-supervisors.ts:185-193` · function · ×1 files · ×1 uses

```ts
export function startThreadSupervisors({ wake, onError }: ThreadSupervisorsOptions): { stop(): Promise<void> }
```

**`supervisorBrainstormTool`** · `packages/agent-factory/src/actions/brainstorm-session.ts:98-101` · function · ×1 files · ×1 uses

```ts
export function supervisorBrainstormTool({ repo }: Brainstorm, origin: string): BrainstormTool
```

The supervisor's brainstorm tool of `brainstorm` for session `origin`, with its plan approval.

**`taskMapContext`** · `packages/agent-factory/src/actions/map-tools.ts:73-76` · function · ×1 files · ×1 uses

```ts
export async function taskMapContext({ id, role = "coder", plan }: TaskRecord, cwd: string, session: string): Promise<MapToolContext>
```

The map context of a task's coder, whose pi session `session` works in the worktree `cwd`.

**`toolRole`** · `packages/agent-factory/src/actions/factory-call.ts:99-103` · function · ×1 files · ×2 uses

```ts
export function toolRole(branch: Iterable<{ type: string }>): ToolRole
```

The caller's role: the one the agent values assign, else coder in a session holding a task, else the supervisor.

**`wakeOrigin`** · `packages/agent-factory/src/actions/thread-supervisors.ts:84` · constant · ×1 files · ×1 uses

```ts
export const wakeOrigin
```

What the tool server's process adds to a wake it gives the engine itself.
