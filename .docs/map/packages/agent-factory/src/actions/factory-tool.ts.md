# `packages/agent-factory/src/actions/factory-tool.ts`

Builds the one `factory` tool agents call: its description, its schema and the text and card of each answer
Entry: The `factory` tool call of the supervisor and of every agent role with factory actions, such as coder or orchestrator

Agents get the factory's actions as a single tool whose offer depends on their role; an action it does not offer can still be run from a shell with the `factory` command. This file derives that tool from the action table, runs each call, and records a call that settles a question, rejection or block as a decision.

Consumes:
- The action table and the dispatcher that checks and runs an action
- Each role's declared list of actions
- The wave's declaration, for the session an orchestrator acts for, and its task keys
- The decision log and the factory's record of tool failures

Provides:
- A schema in which parameters of the same name but different shapes are accepted as any of them; the dispatcher checks each call exactly
- A short text for the model and a card for the user from every result
- The text of `graph.goal` is not scrubbed, so specifications and contracts reach the agent verbatim; `repos.*` text keeps its paths

Invariants:
- An orchestrator's task and wave actions other than `waves.get`, `tasks.get` and `tasks.diff` act only on its own wave: whatever wave it passes is replaced; actions without a wave parameter, such as the graph ones, are not bound here
- A key of its own wave that an orchestrator passes as `id` to `tasks.get` or `tasks.diff`, naming no wave or key, means that task, whatever other waves hold
- An action outside the role's list is answered as unknown
- A result that cannot be shown becomes a receipt, never an error, so the agent does not repeat what already happened
- A failure to read a decision's cause or to store a decision does not fail the call
- The plugin must not import this module; it reads the description and schema from the command line
- An action whose text is not scrubbed scrubs in its view whatever the agent must not see

Facts:
- The cause of a decision is read before the action runs, since the run settles it
- A cause that cannot be read, or a decision that cannot be stored, leaves no logged decision and is recorded as a tool failure of the factory; when even that fails it goes to stderr
- Repair actions are hidden from the supervisor's schema yet still accepted when called
- An orchestrator's decisions are logged under the session that declared its wave

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/actions/namespaces.ts`](namespaces.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](../agents/agent-roles.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/notify/decisions.ts`](../notify/decisions.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/scripts/tool-sizes.ts`](../../scripts/tool-sizes.ts.md)
- [`packages/agent-factory/src/actions/actions-test-kit.ts`](actions-test-kit.ts.md)
- [`packages/agent-factory/src/cli.ts`](../cli.ts.md)
- [`packages/agent-factory/src/plan/architect-runner.ts`](../plan/architect-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`actionView`](#interface-actionView) | function | ×2 | ×2 | The card of `name`'s result from its view, and the agent's text of it; with a cause (`decisions.ts`) the card is a… | `packages/agent-factory/src/actions/factory-tool.ts:162-177` |
| [`callFactoryTool`](#interface-callFactoryTool) | function | ×1 | ×1 | Runs one `factory` tool call: `result` the full view, `card` and `text` its view (`actionView`). An action the agent is… | `packages/agent-factory/src/actions/factory-tool.ts:94-109` |
| [`ToolCallOptions`](#interface-ToolCallOptions) | type | ×0 | ×0 | `wave`: the orchestrator's own wave, required for its calls. | `packages/agent-factory/src/actions/factory-tool.ts:88` |
| [`agentActions`](#interface-agentActions) | function | ×0 | ×0 | The actions `role` may call: its declared list. A declared name that is no action fails the type check here. | `packages/agent-factory/src/actions/factory-tool.ts:50-53` |
| [`factoryToolDescription`](#interface-factoryToolDescription) | function | ×0 | ×0 | The opening sentence, the blurb of each namespace offering an action (namespaces' order), how answers work. | `packages/agent-factory/src/actions/factory-tool.ts:27-36` |
| [`factoryToolParameters`](#interface-factoryToolParameters) | function | ×0 | ×0 | `action` and every param key of `actions` once, described by `PARAM_DESCRIPTIONS` else its first action. Keys whose… | `packages/agent-factory/src/actions/factory-tool.ts:67-85` |
| [`hasView`](#interface-hasView) | function | ×0 | ×0 | Whether an agent may call `name`: it has a view. | `packages/agent-factory/src/actions/factory-tool.ts:42-44` |
| [`offeredActions`](#interface-offeredActions) | function | ×0 | ×0 | The actions the `factory` tool offers `role`: its callable ones, the supervisor's but the repair actions and… | `packages/agent-factory/src/actions/factory-tool.ts:56-59` |

<a id="interface-actionView"></a>

**`actionView`** · `packages/agent-factory/src/actions/factory-tool.ts:162-177` · function · ×2 files · ×2 uses

```ts
export function actionView(name: string, params: unknown, result: unknown, cause: Cause | null = null): { card: FactoryCard; text: string }
```

The card of `name`'s result from its view, and the agent's text of it; with a cause (`decisions.ts`) the
card is a decision, answering the notice key the cause names. A view that fails is a receipt, never a failure.

<a id="interface-callFactoryTool"></a>

**`callFactoryTool`** · `packages/agent-factory/src/actions/factory-tool.ts:94-109` · function · ×1 files · ×1 uses

```ts
export async function callFactoryTool(params: unknown, role: ToolRole, options: ToolCallOptions): Promise<{ text: string; result: unknown; card: FactoryCard }>
```

Runs one `factory` tool call: `result` the full view, `card` and `text` its view (`actionView`). An action the agent
is not offered (a timeline, one its role does not declare) is as unknown as a made-up one.

<a id="interface-ToolCallOptions"></a>

**`ToolCallOptions`** · `packages/agent-factory/src/actions/factory-tool.ts:88` · type · ×0 files · ×0 uses

```ts
export type ToolCallOptions
```

`wave`: the orchestrator's own wave, required for its calls.

<a id="interface-agentActions"></a>

**`agentActions`** · `packages/agent-factory/src/actions/factory-tool.ts:50-53` · function · ×0 files · ×0 uses

```ts
export function agentActions(role: ToolRole): ActionName[]
```

The actions `role` may call: its declared list. A declared name that is no action fails the type check here.

<a id="interface-factoryToolDescription"></a>

**`factoryToolDescription`** · `packages/agent-factory/src/actions/factory-tool.ts:27-36` · function · ×0 files · ×0 uses

```ts
export function factoryToolDescription(actions: readonly ActionName[]): string
```

The opening sentence, the blurb of each namespace offering an action (namespaces' order), how answers work.

<a id="interface-factoryToolParameters"></a>

**`factoryToolParameters`** · `packages/agent-factory/src/actions/factory-tool.ts:67-85` · function · ×0 files · ×0 uses

```ts
export function factoryToolParameters(actions: readonly ActionName[]): { type: "object"; required: ["action"]; properties: Record<string, JsonSchema> }
```

`action` and every param key of `actions` once, described by `PARAM_DESCRIPTIONS` else its first action. Keys whose
shapes differ become `anyOf` the distinct shapes, so every action's arguments pass; the core checks each call exactly.

<a id="interface-hasView"></a>

**`hasView`** · `packages/agent-factory/src/actions/factory-tool.ts:42-44` · function · ×0 files · ×0 uses

```ts
export function hasView(name: string): boolean
```

Whether an agent may call `name`: it has a view.

<a id="interface-offeredActions"></a>

**`offeredActions`** · `packages/agent-factory/src/actions/factory-tool.ts:56-59` · function · ×0 files · ×0 uses

```ts
export function offeredActions(role: ToolRole): ActionName[]
```

The actions the `factory` tool offers `role`: its callable ones, the supervisor's but the repair actions and `SUPERVISOR_UNLISTED`.
