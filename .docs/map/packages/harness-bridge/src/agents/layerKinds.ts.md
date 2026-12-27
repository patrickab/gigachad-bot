# `packages/harness-bridge/src/agents/layerKinds.ts`

Checks an agent's definition and turns its model, thinking, prompts, tools and skills into thread settings.

An agent is made of optional layers. Each kind here validates its own value and says what it changes in a thread; the registry applies them, and agent sources use the same check when reading agents.

Consumes:
- The owner's prompt files, by default under `~/.os/chezmoi/dot_agents/prompts`
- What a harness adapter says about its built-in tools and global instruction files
- The tool servers' tool names

Provides:
- The built-in layer kinds and one check of an agent that collects every problem

Invariants:
- A kind never sees the base role: it replaces by hiding everything and listing its own values
- A missing prompt rejects; a missing skill, model alias or unknown tool is an issue

Facts:
- A tool name is taken as built-in first, then as a tool server's, then as `<connector>/<tool>`
- Code that only checks values builds the kinds with an empty harness list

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
