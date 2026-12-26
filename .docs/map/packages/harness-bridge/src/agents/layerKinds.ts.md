# `packages/harness-bridge/src/agents/layerKinds.ts`

The built-in kinds of agent layer (contract `agent-definition`): model, thinking, prompts, tools and skills, and…

## Directory

- [`packages/harness-bridge/src/agents/`](../agents.md)

## Imports

- [`packages/harness-bridge/src/agents/types.ts`](types.ts.md)
- [`packages/harness-bridge/src/connectors/connector.ts`](../connectors/connector.ts.md)
- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/places/layerFile.ts`](../places/layerFile.ts.md)
- [`packages/harness-bridge/src/places/types.ts`](../places/types.ts.md)
- [`packages/harness-bridge/src/values.ts`](../values.ts.md)

## Imported by

- [`packages/harness-bridge/src/agents/ownAgentSource.ts`](ownAgentSource.ts.md)
- [`packages/harness-bridge/src/agents/registry.ts`](registry.ts.md)
- [`packages/harness-bridge/src/library/library.ts`](../library/library.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`builtinLayerKinds`](#interface-builtinLayerKinds) | function | ×3 | ×3 |  | `packages/harness-bridge/src/agents/layerKinds.ts:44-53` |
| [`checkAgent`](#interface-checkAgent) | function | ×3 | ×3 | Every problem of the agent, each naming its field, and its layers of `kinds` in the order of `kinds`. | `packages/harness-bridge/src/agents/layerKinds.ts:56-75` |
| [`ParsedLayer`](#interface-ParsedLayer) | type | ×0 | ×0 | A layer of an agent with the kind that knows it, its value as that kind parsed it. | `packages/harness-bridge/src/agents/layerKinds.ts:42` |

<a id="interface-builtinLayerKinds"></a>

**`builtinLayerKinds`** · `packages/harness-bridge/src/agents/layerKinds.ts:44-53` · function · ×3 files · ×3 uses

```ts
export function builtinLayerKinds(options: KindOptions): LayerKind[]
```

<a id="interface-checkAgent"></a>

**`checkAgent`** · `packages/harness-bridge/src/agents/layerKinds.ts:56-75` · function · ×3 files · ×3 uses

```ts
export function checkAgent(
  agent: GeneralAgent,
  kinds: readonly LayerKind[],
): { problems: string[]; layers: ParsedLayer[] }
```

Every problem of the agent, each naming its field, and its layers of `kinds` in the order of `kinds`.

<a id="interface-ParsedLayer"></a>

**`ParsedLayer`** · `packages/harness-bridge/src/agents/layerKinds.ts:42` · type · ×0 files · ×0 uses

```ts
export type ParsedLayer
```

A layer of an agent with the kind that knows it, its value as that kind parsed it.
