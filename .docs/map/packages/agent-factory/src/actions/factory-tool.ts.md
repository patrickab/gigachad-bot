# `packages/agent-factory/src/actions/factory-tool.ts`

The `factory` tool as Pi offers it: description, schema and answer, built from `ACTIONS`.

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/action.ts`](action.ts.md)
- [`packages/agent-factory/src/actions/namespaces.ts`](namespaces.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](../agents/agent-roles.ts.md)
- [`packages/agent-factory/src/base/card.ts`](../base/card.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)
- [`packages/agent-factory/src/notify/decisions.ts`](../notify/decisions.ts.md)
- [`packages/agent-factory/src/views/cards.ts`](../views/cards.ts.md)
- [`packages/agent-factory/src/wave/wave-store.ts`](../wave/wave-store.ts.md)

## Imported by

- [`packages/agent-factory/scripts/tool-sizes.ts`](../../scripts/tool-sizes.ts.md)
- [`packages/agent-factory/src/cli.ts`](../cli.ts.md)
- [`packages/agent-factory/src/plan/architect-runner.ts`](../plan/architect-runner.ts.md)
- [`packages/agent-factory/src/wave/wave-runner.ts`](../wave/wave-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`callFactoryTool`](#interface-callFactoryTool) | function | ×3 | ×4 | Runs one `factory` tool call: `result` the full view, `card` and `text` its view (`actionView`). An action the agent is… | `packages/agent-factory/src/actions/factory-tool.ts:90-102` |
| [`actionView`](#interface-actionView) | function | ×1 | ×2 | The card of `name`'s result from its view, and the agent's text of it; with a cause (`decisions.ts`) the card is a… | `packages/agent-factory/src/actions/factory-tool.ts:135-150` |
| [`factoryToolDescription`](#interface-factoryToolDescription) | function | ×1 | ×1 | The opening sentence, the blurb of each namespace offering an action (namespaces' order), how answers work. | `packages/agent-factory/src/actions/factory-tool.ts:23-32` |
| [`factoryToolParameters`](#interface-factoryToolParameters) | function | ×1 | ×1 | `action` and every param key of `actions` once, described by `PARAM_DESCRIPTIONS` else its first action. Keys whose… | `packages/agent-factory/src/actions/factory-tool.ts:63-81` |
| [`hasView`](#interface-hasView) | function | ×1 | ×1 | Whether an agent may call `name`: it has a view. | `packages/agent-factory/src/actions/factory-tool.ts:38-40` |
| [`offeredActions`](#interface-offeredActions) | function | ×1 | ×1 | The actions the `factory` tool offers `role`: its callable ones, the supervisor's but the repair actions. | `packages/agent-factory/src/actions/factory-tool.ts:52-55` |
| [`ToolCallOptions`](#interface-ToolCallOptions) | type | ×0 | ×0 | `wave`: the orchestrator's own wave, required for its calls. | `packages/agent-factory/src/actions/factory-tool.ts:84` |
| [`agentActions`](#interface-agentActions) | function | ×0 | ×0 | The actions `role` may call: its declared list. A declared name that is no action fails the type check here. | `packages/agent-factory/src/actions/factory-tool.ts:46-49` |

<a id="interface-callFactoryTool"></a>

**`callFactoryTool`** · `packages/agent-factory/src/actions/factory-tool.ts:90-102` · function · ×3 files · ×4 uses

```ts
export async function callFactoryTool(params: unknown, role: ToolRole, options: ToolCallOptions): Promise<{ text: string; result: unknown; card: FactoryCard }>
```

Runs one `factory` tool call: `result` the full view, `card` and `text` its view (`actionView`). An action the agent
is not offered (a timeline, one its role does not declare) is as unknown as a made-up one.

<a id="interface-actionView"></a>

**`actionView`** · `packages/agent-factory/src/actions/factory-tool.ts:135-150` · function · ×1 files · ×2 uses

```ts
export function actionView(name: string, params: unknown, result: unknown, cause: Cause | null = null): { card: FactoryCard; text: string }
```

The card of `name`'s result from its view, and the agent's text of it; with a cause (`decisions.ts`) the
card is a decision, answering the notice key the cause names. A view that fails is a receipt, never a failure.

<a id="interface-factoryToolDescription"></a>

**`factoryToolDescription`** · `packages/agent-factory/src/actions/factory-tool.ts:23-32` · function · ×1 files · ×1 uses

```ts
export function factoryToolDescription(actions: readonly ActionName[]): string
```

The opening sentence, the blurb of each namespace offering an action (namespaces' order), how answers work.

<a id="interface-factoryToolParameters"></a>

**`factoryToolParameters`** · `packages/agent-factory/src/actions/factory-tool.ts:63-81` · function · ×1 files · ×1 uses

```ts
export function factoryToolParameters(actions: readonly ActionName[]): { type: "object"; required: ["action"]; properties: Record<string, JsonSchema> }
```

`action` and every param key of `actions` once, described by `PARAM_DESCRIPTIONS` else its first action. Keys whose
shapes differ become `anyOf` the distinct shapes, so every action's arguments pass; the core checks each call exactly.

<a id="interface-hasView"></a>

**`hasView`** · `packages/agent-factory/src/actions/factory-tool.ts:38-40` · function · ×1 files · ×1 uses

```ts
export function hasView(name: string): boolean
```

Whether an agent may call `name`: it has a view.

<a id="interface-offeredActions"></a>

**`offeredActions`** · `packages/agent-factory/src/actions/factory-tool.ts:52-55` · function · ×1 files · ×1 uses

```ts
export function offeredActions(role: ToolRole): ActionName[]
```

The actions the `factory` tool offers `role`: its callable ones, the supervisor's but the repair actions.

<a id="interface-ToolCallOptions"></a>

**`ToolCallOptions`** · `packages/agent-factory/src/actions/factory-tool.ts:84` · type · ×0 files · ×0 uses

```ts
export type ToolCallOptions
```

`wave`: the orchestrator's own wave, required for its calls.

<a id="interface-agentActions"></a>

**`agentActions`** · `packages/agent-factory/src/actions/factory-tool.ts:46-49` · function · ×0 files · ×0 uses

```ts
export function agentActions(role: ToolRole): ActionName[]
```

The actions `role` may call: its declared list. A declared name that is no action fails the type check here.
