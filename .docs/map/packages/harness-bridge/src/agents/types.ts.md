# `packages/harness-bridge/src/agents/types.ts`

Public types of agents: an agent's data, agent sources, kinds of layer and the registry.

An agent is who a thread is (name, description, prompt, optional layers); how it runs stays in the base role.

Consumes:
- The thread deviations of `places/types.ts`, which a layer kind answers

Provides:
- The contract of agent sources, layer kinds and the registry, exported from the package entry

Invariants:
- A source and a layer kind are asked anew for every resolution and never see the base role or another layer's value
- A kind's `apply` also runs to list agents, so it must stay read-only, fast and off the network
- Nothing here names a harness

## Directory

- [`packages/harness-bridge/src/agents/`](../agents.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/places/types.ts`](../places/types.ts.md)

## Imported by

- [`packages/harness-bridge/src/agents/agentRole.ts`](agentRole.ts.md)
- [`packages/harness-bridge/src/agents/layerKinds.ts`](layerKinds.ts.md)
- [`packages/harness-bridge/src/agents/ownAgentSource.ts`](ownAgentSource.ts.md)
- [`packages/harness-bridge/src/agents/registry.ts`](registry.ts.md)
- [`packages/harness-bridge/src/connectors/connectorKinds.ts`](../connectors/connectorKinds.ts.md)
- [`packages/harness-bridge/src/index.ts`](../index.ts.md)
- [`packages/harness-bridge/src/library/claudeAgentFile.ts`](../library/claudeAgentFile.ts.md)
- [`packages/harness-bridge/src/library/library.ts`](../library/library.ts.md)
- [`packages/harness-bridge/src/library/storage.ts`](../library/storage.ts.md)
- [`packages/harness-bridge/src/library/types.ts`](../library/types.ts.md)
- [`packages/harness-bridge/src/places/resolvePlace.ts`](../places/resolvePlace.ts.md)
- [`packages/harness-bridge/src/places/types.ts`](../places/types.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AgentId`](#interface-AgentId) | type | ×7 | ×8 | Opaque: `&lt;source id>:&lt;name in that source>`, e.g. `own:reviewer`. Compare with === only; only the registry splits it. | `packages/harness-bridge/src/agents/types.ts:10` |
| [`GeneralAgent`](#interface-GeneralAgent) | type | ×7 | ×11 |  | `packages/harness-bridge/src/agents/types.ts:15-23` |
| [`AgentIssue`](#interface-AgentIssue) | type | ×6 | ×11 | What a person must know about an agent. `text` is one sentence, ready to show, without secrets. | `packages/harness-bridge/src/agents/types.ts:55-61` |
| [`AgentLayers`](#interface-AgentLayers) | type | ×4 | ×6 | All optional; an absent layer means: what the base has. `[]` is a value, not absence. | `packages/harness-bridge/src/agents/types.ts:26-42` |
| [`AgentSource`](#interface-AgentSource) | type | ×4 | ×6 | Where agents and named skills come from. Called anew for every resolution (it caches for itself if it must) and never… | `packages/harness-bridge/src/agents/types.ts:67-76` |
| [`AgentRef`](#interface-AgentRef) | type | ×3 | ×6 | `version`: null for an agent read live (the owner's files); else fixed, and the same ref always reads the same agent. | `packages/harness-bridge/src/agents/types.ts:13` |
| [`LayerKind`](#interface-LayerKind) | type | ×3 | ×12 | One kind of layer: how its value is checked and what it adds to a thread. Called anew for every resolution and never… | `packages/harness-bridge/src/agents/types.ts:82-91` |
| [`LayerRef`](#interface-LayerRef) | type | ×3 | ×14 | Something named by a layer. | `packages/harness-bridge/src/agents/types.ts:45-52` |
| [`AgentRegistry`](#interface-AgentRegistry) | type | ×2 | ×4 |  | `packages/harness-bridge/src/agents/types.ts:119-138` |
| [`AgentRegistryOptions`](#interface-AgentRegistryOptions) | type | ×2 | ×3 |  | `packages/harness-bridge/src/agents/types.ts:102-117` |
| [`AgentHarness`](#interface-AgentHarness) | type | ×1 | ×2 | What a harness adapter tells the layers about its harness. | `packages/harness-bridge/src/agents/types.ts:94-100` |

<a id="interface-AgentId"></a>

**`AgentId`** · `packages/harness-bridge/src/agents/types.ts:10` · type · ×7 files · ×8 uses

```ts
export type AgentId
```

Opaque: `<source id>:<name in that source>`, e.g. `own:reviewer`. Compare with === only; only the registry splits it.

<a id="interface-GeneralAgent"></a>

**`GeneralAgent`** · `packages/harness-bridge/src/agents/types.ts:15-23` · type · ×7 files · ×11 uses

```ts
export type GeneralAgent
```

<a id="interface-AgentIssue"></a>

**`AgentIssue`** · `packages/harness-bridge/src/agents/types.ts:55-61` · type · ×6 files · ×11 uses

```ts
export type AgentIssue
```

What a person must know about an agent. `text` is one sentence, ready to show, without secrets.

<a id="interface-AgentLayers"></a>

**`AgentLayers`** · `packages/harness-bridge/src/agents/types.ts:26-42` · type · ×4 files · ×6 uses

```ts
export type AgentLayers
```

All optional; an absent layer means: what the base has. `[]` is a value, not absence.

<a id="interface-AgentSource"></a>

**`AgentSource`** · `packages/harness-bridge/src/agents/types.ts:67-76` · type · ×4 files · ×6 uses

```ts
export type AgentSource
```

Where agents and named skills come from. Called anew for every resolution (it caches for itself if it must) and
never sees the base role or another layer's value.

<a id="interface-AgentRef"></a>

**`AgentRef`** · `packages/harness-bridge/src/agents/types.ts:13` · type · ×3 files · ×6 uses

```ts
export type AgentRef
```

`version`: null for an agent read live (the owner's files); else fixed, and the same ref always reads the same agent.

<a id="interface-LayerKind"></a>

**`LayerKind`** · `packages/harness-bridge/src/agents/types.ts:82-91` · type · ×3 files · ×12 uses

```ts
export type LayerKind<Value extends Json = Json>
```

One kind of layer: how its value is checked and what it adds to a thread. Called anew for every resolution and
never sees the base role or another layer's value.

<a id="interface-LayerRef"></a>

**`LayerRef`** · `packages/harness-bridge/src/agents/types.ts:45-52` · type · ×3 files · ×14 uses

```ts
export type LayerRef
```

Something named by a layer.

<a id="interface-AgentRegistry"></a>

**`AgentRegistry`** · `packages/harness-bridge/src/agents/types.ts:119-138` · type · ×2 files · ×4 uses

```ts
export type AgentRegistry
```

<a id="interface-AgentRegistryOptions"></a>

**`AgentRegistryOptions`** · `packages/harness-bridge/src/agents/types.ts:102-117` · type · ×2 files · ×3 uses

```ts
export type AgentRegistryOptions
```

<a id="interface-AgentHarness"></a>

**`AgentHarness`** · `packages/harness-bridge/src/agents/types.ts:94-100` · type · ×1 files · ×2 uses

```ts
export type AgentHarness
```

What a harness adapter tells the layers about its harness.
