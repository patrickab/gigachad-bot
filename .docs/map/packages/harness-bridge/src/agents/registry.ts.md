# `packages/harness-bridge/src/agents/registry.ts`

The registry of agents: lists those of all sources and resolves one into the settings it adds to a thread.

It is the one part that knows several sources, layer kinds and harnesses, so a new one is passed in and nothing here changes.

Consumes:
- Agent sources, layer kinds and what harness adapters say about their harness

Provides:
- The list of all agents and one agent as thread layers with its issues

Invariants:
- Only the registry splits an `AgentId`: the text before the first `:` names the source
- A layer that has no effect or names something unavailable is an issue, in listing and resolving

Facts:
- Nothing is cached: everything is read anew at each call
- Listing logs and leaves out what is broken, resolving rejects with `PlaceError`

## Directory

- [`packages/harness-bridge/src/agents/`](../agents.md)

## Imports

- [`packages/harness-bridge/src/agents/layerKinds.ts`](layerKinds.ts.md)
- [`packages/harness-bridge/src/agents/types.ts`](types.ts.md)
- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/places/types.ts`](../places/types.ts.md)

## Imported by

- [`packages/harness-bridge/src/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`createAgentRegistry`](#interface-createAgentRegistry) | function | ×0 | ×0 | The registry reads its sources anew at each call. | `packages/harness-bridge/src/agents/registry.ts:21-77` |

<a id="interface-createAgentRegistry"></a>

**`createAgentRegistry`** · `packages/harness-bridge/src/agents/registry.ts:21-77` · function · ×0 files · ×0 uses

```ts
export function createAgentRegistry(options: AgentRegistryOptions): AgentRegistry
```

The registry reads its sources anew at each call.
