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
| [`AgentId`](#interface-AgentId) | type | ×7 | ×8 | Opaque: `&lt;source id>:&lt;name in that source>`, e.g. `own:reviewer`. Compare with === only. | `packages/harness-bridge/src/agents/types.ts:7` |
| [`AgentIssue`](#interface-AgentIssue) | type | ×6 | ×11 | What a person must know about an agent. `text` is one sentence, ready to show, without secrets. | `packages/harness-bridge/src/agents/types.ts:52-58` |
| [`GeneralAgent`](#interface-GeneralAgent) | type | ×6 | ×10 |  | `packages/harness-bridge/src/agents/types.ts:12-20` |
| [`AgentSource`](#interface-AgentSource) | type | ×4 | ×6 | Where agents and named skills come from. Asked anew for every resolution: a source that needs a cache keeps its own. | `packages/harness-bridge/src/agents/types.ts:61-70` |
| [`AgentLayers`](#interface-AgentLayers) | type | ×3 | ×5 | All optional; an absent layer means: what the base has. `[]` is a value, not absence. | `packages/harness-bridge/src/agents/types.ts:23-39` |
| [`AgentRef`](#interface-AgentRef) | type | ×3 | ×6 | `version`: null for an agent read live (the owner's files); else fixed, and the same ref always reads the same agent. | `packages/harness-bridge/src/agents/types.ts:10` |
| [`LayerKind`](#interface-LayerKind) | type | ×3 | ×11 | One kind of layer: how its value is checked and what it adds to a thread. | `packages/harness-bridge/src/agents/types.ts:73-82` |
| [`LayerRef`](#interface-LayerRef) | type | ×3 | ×15 | Something named by a layer. | `packages/harness-bridge/src/agents/types.ts:42-49` |
| [`AgentRegistry`](#interface-AgentRegistry) | type | ×2 | ×4 |  | `packages/harness-bridge/src/agents/types.ts:110-129` |
| [`AgentRegistryOptions`](#interface-AgentRegistryOptions) | type | ×2 | ×3 |  | `packages/harness-bridge/src/agents/types.ts:93-108` |
| [`AgentHarness`](#interface-AgentHarness) | type | ×1 | ×2 | What layers need to know of a harness. | `packages/harness-bridge/src/agents/types.ts:85-91` |

<a id="interface-AgentId"></a>

**`AgentId`** · `packages/harness-bridge/src/agents/types.ts:7` · type · ×7 files · ×8 uses

```ts
export type AgentId
```

Opaque: `<source id>:<name in that source>`, e.g. `own:reviewer`. Compare with === only.

<a id="interface-AgentIssue"></a>

**`AgentIssue`** · `packages/harness-bridge/src/agents/types.ts:52-58` · type · ×6 files · ×11 uses

```ts
export type AgentIssue
```

What a person must know about an agent. `text` is one sentence, ready to show, without secrets.

<a id="interface-GeneralAgent"></a>

**`GeneralAgent`** · `packages/harness-bridge/src/agents/types.ts:12-20` · type · ×6 files · ×10 uses

```ts
export type GeneralAgent
```

<a id="interface-AgentSource"></a>

**`AgentSource`** · `packages/harness-bridge/src/agents/types.ts:61-70` · type · ×4 files · ×6 uses

```ts
export type AgentSource
```

Where agents and named skills come from. Asked anew for every resolution: a source that needs a cache keeps its own.

<a id="interface-AgentLayers"></a>

**`AgentLayers`** · `packages/harness-bridge/src/agents/types.ts:23-39` · type · ×3 files · ×5 uses

```ts
export type AgentLayers
```

All optional; an absent layer means: what the base has. `[]` is a value, not absence.

<a id="interface-AgentRef"></a>

**`AgentRef`** · `packages/harness-bridge/src/agents/types.ts:10` · type · ×3 files · ×6 uses

```ts
export type AgentRef
```

`version`: null for an agent read live (the owner's files); else fixed, and the same ref always reads the same agent.

<a id="interface-LayerKind"></a>

**`LayerKind`** · `packages/harness-bridge/src/agents/types.ts:73-82` · type · ×3 files · ×11 uses

```ts
export type LayerKind<Value extends Json = Json>
```

One kind of layer: how its value is checked and what it adds to a thread.

<a id="interface-LayerRef"></a>

**`LayerRef`** · `packages/harness-bridge/src/agents/types.ts:42-49` · type · ×3 files · ×15 uses

```ts
export type LayerRef
```

Something named by a layer.

<a id="interface-AgentRegistry"></a>

**`AgentRegistry`** · `packages/harness-bridge/src/agents/types.ts:110-129` · type · ×2 files · ×4 uses

```ts
export type AgentRegistry
```

<a id="interface-AgentRegistryOptions"></a>

**`AgentRegistryOptions`** · `packages/harness-bridge/src/agents/types.ts:93-108` · type · ×2 files · ×3 uses

```ts
export type AgentRegistryOptions
```

<a id="interface-AgentHarness"></a>

**`AgentHarness`** · `packages/harness-bridge/src/agents/types.ts:85-91` · type · ×1 files · ×2 uses

```ts
export type AgentHarness
```

What layers need to know of a harness.
