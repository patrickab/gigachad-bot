# `packages/agent-factory/src/actions`

Defines the agent factory's commands and the one tool through which agents call those offered to their role.

An action is one command of the factory, such as starting a task or landing a plan. The command line, the agents' tool and other programs such as gigachad's backend all call actions here, so a command's parameters, help text, execution and the card shown to people are declared once. The work itself is done by the factory's domains (tasks, waves of tasks, plans, workspaces); an action checks the parameters, hands over and shapes the answer.

A call names an action and passes JSON to the dispatcher in `namespaces.ts`, which checks the parameters, runs the action and returns plain JSON or fails with the factory's own error type. For agents, `factory-tool.ts` sits in front: it offers the actions of the agent's role, keeps a wave's orchestrator to its own wave, turns the result into text and a card, and, when the call has a session, logs decisions: each retry, cancellation or change of a task, wave or contract and each message to an orchestrator, but a message to a task or tasks added to a wave only when they answer a question or a block. Long work such as gate proofs, workspace landings and reviews goes on in the background after the call has answered. The action modules build the notices of ended gate proofs, scouts, architect turns and after-landing commands, which the Pi plugin, or the factory's tool server for a supervisor thread of another program, fetches for the session through `actions-notices.ts`; the end of a workspace landing or review makes no notice. A caller that gets none can block on the wait action in `actions-tasks.ts`, which watches tasks, waves, gate proofs and workspaces.

## Boundaries

- Only `namespaces.ts` and tests import the action modules; the help and notices modules get the action table and the notices handed in, so none imports back
- The Pi plugin must not import `factory-tool.ts`: it reads the tool's description and schema from the command line
- An action without a view is never offered to an agent: the brainstorm actions that run in the user's name, the access grants and the notices stay without one. A view alone offers nothing: `config.write` has one, but no role lists it

## Where to change

- Add a new group of actions: `packages/agent-factory/src/actions/action.ts`, `packages/agent-factory/src/actions/namespaces.ts`
- Change which questions the supervisor must take to the owner: `packages/agent-factory/src/actions/actions-decisions.ts`
- Change how a caller waits for tasks, waves, proofs or workspaces to finish: `packages/agent-factory/src/actions/actions-tasks.ts`
- Change the overview of a session that interfaces draw: tree, costs, agents and brainstorm: `packages/agent-factory/src/actions/actions-waves.ts`
- Reword a parameter description that several actions share: `packages/agent-factory/src/actions/action.ts`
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
| [`actions-gates.ts`](actions/actions-gates.ts.md)           | Action that runs a branch's merge checks in the background, and the notice of how that run ended |
| [`actions-grants.ts`](actions/actions-grants.ts.md)         | Command-line actions that let a chat thread outside the factory act as its supervisor, by issuing access grants |
| [`actions-help.ts`](actions/actions-help.ts.md)             | Action that explains the factory's actions: a one-line list of all of them, or one in full |
| [`actions-insights.ts`](actions/actions-insights.ts.md)     | Action that answers aggregated figures of the factory's waves: cost, time, outliers, failures and trends |
| [`actions-map.ts`](actions/actions-map.ts.md)               | Action that previews which parts of a repository's map an agent role gets, with token estimates |
| [`actions-notices.ts`](actions/actions-notices.ts.md)       | Actions with which the Pi plugin fetches the notices due to a session and gives back the undelivered ones |
| [`actions-plans.ts`](actions/actions-plans.ts.md)           | Actions to start approved plans, land a finished one, read its state and cost report, and settle its open points |
| [`actions-release.ts`](actions/actions-release.ts.md)       | Actions to check whether the factory's own installed release is out of date and to promote a newer one |
| [`actions-scouts.ts`](actions/actions-scouts.ts.md)         | Actions to send a read-only scout that answers a question about the code, and to read its report |
| [`actions-settings.ts`](actions/actions-settings.ts.md)     | Actions for setting the factory up: allowed models, registered repositories, branches, settings and factory.yaml |
| [`actions-tasks.ts`](actions/actions-tasks.ts.md)           | Actions on single coding tasks: list, inspect, start, message, retry, change, cancel, remove and wait for them |
| [`actions-test-kit.ts`](actions/actions-test-kit.ts.md)     | Test helper that replaces the process running a factory task, so action tests start no real agent |
| [`actions-waves.ts`](actions/actions-waves.ts.md)           | Actions on waves, groups of tasks built on one branch: declare, extend, inspect, retry, change, message, cancel |
| [`actions-workspaces.ts`](actions/actions-workspaces.ts.md) | Actions on workspaces, long-lived worktrees outside agents work in: open, sync, review, land, rename, release |
| [`factory-tool.ts`](actions/factory-tool.ts.md)             | Builds the one `factory` tool agents call: its description, its schema and the text and card of each answer |
| [`namespaces.ts`](actions/namespaces.ts.md)                 | Collects all factory actions into one table and runs any of them by name after checking its parameters |

## Entry points

- [`packages/agent-factory/src/actions/factory-tool.ts`](actions/factory-tool.ts.md) — The `factory` tool call of the supervisor and of every agent role with factory actions, such as coder or orchestrator
- [`packages/agent-factory/src/actions/namespaces.ts`](actions/namespaces.ts.md) — Every factory action, called by name with JSON parameters

## Imports from

- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/agents/`](agents.md)
- [`packages/agent-factory/src/base/`](base.md)
- [`packages/agent-factory/src/central/`](central.md)
- [`packages/agent-factory/src/notify/`](notify.md)
- [`packages/agent-factory/src/plan/`](plan.md)
- [`packages/agent-factory/src/stats/`](stats.md)
- [`packages/agent-factory/src/task/`](task.md)
- [`packages/agent-factory/src/views/`](views.md)
- [`packages/agent-factory/src/wave/`](wave.md)
- [`packages/agent-factory/src/workspace/`](workspace.md)

## Imported by

- [`packages/agent-factory/scripts/`](../scripts.md)
- [`packages/agent-factory/src/`](../src.md)
- [`packages/agent-factory/src/pi/`](pi.md)
- [`packages/agent-factory/src/plan/`](plan.md)
- [`packages/agent-factory/src/wave/`](wave.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`callAction`](actions/namespaces.ts.md#interface-callAction) | function | ×5 | ×8 | Runs the action `name` with `params` (`CallOptions`). Resolves with plain JSON, rejects with a `FactoryError`. | `packages/agent-factory/src/actions/namespaces.ts:129` |
| [`ActionResult`](actions/namespaces.ts.md#interface-ActionResult) | type | ×3 | ×3 | What the action `N` answers. | `packages/agent-factory/src/actions/namespaces.ts:72` |
| [`callFactoryTool`](actions/factory-tool.ts.md#interface-callFactoryTool) | function | ×3 | ×4 | Runs one `factory` tool call: `result` the full view, `card` and `text` its view (`actionView`). An action the agent is… | `packages/agent-factory/src/actions/factory-tool.ts:90-102` |
| [`ACTIONS`](actions/namespaces.ts.md#interface-ACTIONS) | constant | ×2 | ×6 | Every namespace's actions, in the namespaces' order. Two namespaces naming one action fail on load. | `packages/agent-factory/src/actions/namespaces.ts:75-83` |
| [`ActionName`](actions/namespaces.ts.md#interface-ActionName) | type | ×2 | ×1 | The name of an action of a namespace in `NAMESPACES`. | `packages/agent-factory/src/actions/namespaces.ts:67` |
| [`primaryOf`](actions/action.ts.md#interface-primaryOf) | function | ×2 | ×2 | The primary checkout of the repository `repo` is in. | `packages/agent-factory/src/actions/action.ts:179-186` |
| [`ActionSpec`](actions/action.ts.md#interface-ActionSpec) | interface | ×1 | ×0 | What an action's JSON holds. | `packages/agent-factory/src/actions/action.ts:45-53` |
| [`CallOptions`](actions/namespaces.ts.md#interface-CallOptions) | interface | ×1 | ×0 | `cwd`: where relative `repo` params start. `signal`: aborts a `tasks.start` before its runner is spawned. `env`: the… | `packages/agent-factory/src/actions/namespaces.ts:91-97` |
| [`actionView`](actions/factory-tool.ts.md#interface-actionView) | function | ×1 | ×2 | The card of `name`'s result from its view, and the agent's text of it; with a cause (`decisions.ts`) the card is a… | `packages/agent-factory/src/actions/factory-tool.ts:135-150` |
| [`agentActions`](actions/action.ts.md#interface-agentActions) | function | ×1 | ×1 | The action list, one line per action: `name {params} - summary`. With `name`: that action's summary and every param in… | `packages/agent-factory/src/actions/action.ts:231-238` |
| [`factoryToolDescription`](actions/factory-tool.ts.md#interface-factoryToolDescription) | function | ×1 | ×1 | The opening sentence, the blurb of each namespace offering an action (namespaces' order), how answers work. | `packages/agent-factory/src/actions/factory-tool.ts:23-32` |
| [`factoryToolParameters`](actions/factory-tool.ts.md#interface-factoryToolParameters) | function | ×1 | ×1 | `action` and every param key of `actions` once, described by `PARAM_DESCRIPTIONS` else its first action. Keys whose… | `packages/agent-factory/src/actions/factory-tool.ts:63-81` |
| [`hasView`](actions/factory-tool.ts.md#interface-hasView) | function | ×1 | ×1 | Whether an agent may call `name`: it has a view. | `packages/agent-factory/src/actions/factory-tool.ts:38-40` |
| [`offeredActions`](actions/factory-tool.ts.md#interface-offeredActions) | function | ×1 | ×1 | The actions the `factory` tool offers `role`: its callable ones, the supervisor's but the repair actions. | `packages/agent-factory/src/actions/factory-tool.ts:52-55` |

**`callAction`** · `packages/agent-factory/src/actions/namespaces.ts:129` · function · ×5 files · ×8 uses

```ts
export async function callAction<N extends ActionName>(name: N, params?: unknown, options?: CallOptions): Promise<ActionResult<N>>
```

Runs the action `name` with `params` (`CallOptions`). Resolves with plain JSON, rejects with a `FactoryError`.

**`ActionResult`** · `packages/agent-factory/src/actions/namespaces.ts:72` · type · ×3 files · ×3 uses

```ts
export type ActionResult<N extends ActionName>
```

What the action `N` answers.

**`callFactoryTool`** · `packages/agent-factory/src/actions/factory-tool.ts:90-102` · function · ×3 files · ×4 uses

```ts
export async function callFactoryTool(params: unknown, role: ToolRole, options: ToolCallOptions): Promise<{ text: string; result: unknown; card: FactoryCard }>
```

Runs one `factory` tool call: `result` the full view, `card` and `text` its view (`actionView`). An action the agent
is not offered (a timeline, one its role does not declare) is as unknown as a made-up one.

**`ACTIONS`** · `packages/agent-factory/src/actions/namespaces.ts:75-83` · constant · ×2 files · ×6 uses

```ts
export const ACTIONS
```

Every namespace's actions, in the namespaces' order. Two namespaces naming one action fail on load.

**`ActionName`** · `packages/agent-factory/src/actions/namespaces.ts:67` · type · ×2 files · ×1 uses

```ts
export type ActionName
```

The name of an action of a namespace in `NAMESPACES`.

**`primaryOf`** · `packages/agent-factory/src/actions/action.ts:179-186` · function · ×2 files · ×2 uses

```ts
export async function primaryOf(repo: string, cwd: string | undefined): Promise<string>
```

The primary checkout of the repository `repo` is in.

**`ActionSpec`** · `packages/agent-factory/src/actions/action.ts:45-53` · interface · ×1 files · ×0 uses

```ts
export interface ActionSpec
```

What an action's JSON holds.

**`CallOptions`** · `packages/agent-factory/src/actions/namespaces.ts:91-97` · interface · ×1 files · ×0 uses

```ts
export interface CallOptions
```

`cwd`: where relative `repo` params start. `signal`: aborts a `tasks.start` before its runner is spawned. `env`: the
environment of every runner the action starts (default `process.env`). `origin`: the calling Pi session's id
(`tasks.start` and `waves.start` record it); the CLI gives none. `sender`: who a message to a task is from, the
supervisor unless the orchestrator's `factory` tool calls.

**`actionView`** · `packages/agent-factory/src/actions/factory-tool.ts:135-150` · function · ×1 files · ×2 uses

```ts
export function actionView(name: string, params: unknown, result: unknown, cause: Cause | null = null): { card: FactoryCard; text: string }
```

The card of `name`'s result from its view, and the agent's text of it; with a cause (`decisions.ts`) the
card is a decision, answering the notice key the cause names. A view that fails is a receipt, never a failure.

**`agentActions`** · `packages/agent-factory/src/actions/action.ts:231-238` · function · ×1 files · ×1 uses

```ts
export function agentActions(actions: Readonly<Record<string, ActionSpec>>, name?: string): string
```

The action list, one line per action: `name {params} - summary`. With `name`: that action's summary and every param
in full (type, bounds, description, nested fields), then its `help` text.

**`factoryToolDescription`** · `packages/agent-factory/src/actions/factory-tool.ts:23-32` · function · ×1 files · ×1 uses

```ts
export function factoryToolDescription(actions: readonly ActionName[]): string
```

The opening sentence, the blurb of each namespace offering an action (namespaces' order), how answers work.

**`factoryToolParameters`** · `packages/agent-factory/src/actions/factory-tool.ts:63-81` · function · ×1 files · ×1 uses

```ts
export function factoryToolParameters(actions: readonly ActionName[]): { type: "object"; required: ["action"]; properties: Record<string, JsonSchema> }
```

`action` and every param key of `actions` once, described by `PARAM_DESCRIPTIONS` else its first action. Keys whose
shapes differ become `anyOf` the distinct shapes, so every action's arguments pass; the core checks each call exactly.

**`hasView`** · `packages/agent-factory/src/actions/factory-tool.ts:38-40` · function · ×1 files · ×1 uses

```ts
export function hasView(name: string): boolean
```

Whether an agent may call `name`: it has a view.

**`offeredActions`** · `packages/agent-factory/src/actions/factory-tool.ts:52-55` · function · ×1 files · ×1 uses

```ts
export function offeredActions(role: ToolRole): ActionName[]
```

The actions the `factory` tool offers `role`: its callable ones, the supervisor's but the repair actions.
