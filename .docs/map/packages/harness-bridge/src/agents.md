# `packages/harness-bridge/src/agents`

Defines who an agent thread is: reads agents and their optional settings and turns them into settings for a thread.

An agent is a name, a description, a prompt and optional layers such as a model, tools or skills; how it runs normally stays in the role the thread is based on. A source reads agents, here the owner's Markdown files, and further sources can be passed in. The registry finds an agent by its id, checks it, and lets each kind of layer answer what it adds to the thread. A missing skill or model alias, or a setting without effect, is reported as an issue and the agent still runs; an invalid agent or a missing prompt is refused, and a listing logs it and leaves it out.

An application that ships its own agents can skip the registry: one agent file is read from a path and `agentRole.ts` makes a role that runs that agent alone, with the harness and model the caller passes. It refuses an agent that names no tools, a tool that is not built in, or any layer beside tools.

## Boundaries

- Names no harness: what is special to one is passed in to the registry
- The registry answers layers only; merging them with the other settings of a thread belongs to `places/`

## Parent

- [`packages/harness-bridge/src/`](../src.md)

## Contents

| Name                                               | Description |
| -------------------------------------------------- | --- |
| [`agentRole.ts`](agents/agentRole.ts.md)           | Makes a role that runs one agent without a base role below it. |
| [`layerKinds.ts`](agents/layerKinds.ts.md)         | Checks an agent's definition and turns its model, thinking, prompts, tools and skills into thread settings. |
| [`ownAgentSource.ts`](agents/ownAgentSource.ts.md) | Reads the owner's agent files, one markdown file per agent, and offers them as a source of agents. |
| [`registry.ts`](agents/registry.ts.md)             | The registry of agents: lists those of all sources and resolves one into the settings it adds to a thread. |
| [`types.ts`](agents/types.ts.md)                   | Public types of agents: an agent's data, agent sources, kinds of layer and the registry. |

## Imports from

- [`packages/harness-bridge/src/`](../src.md)
- [`packages/harness-bridge/src/connectors/`](connectors.md)
- [`packages/harness-bridge/src/places/`](places.md)
- [`packages/harness-bridge/src/roles/`](roles.md)
- [`packages/harness-bridge/src/skills/`](skills.md)

## Imported by

- [`packages/harness-bridge/src/`](../src.md)
- [`packages/harness-bridge/src/connectors/`](connectors.md)
- [`packages/harness-bridge/src/library/`](library.md)
- [`packages/harness-bridge/src/places/`](places.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`AgentId`](agents/types.ts.md#interface-AgentId) | type | ×4 | ×5 | Opaque: `&lt;source id>:&lt;name in that source>`, e.g. `own:reviewer`. Compare with === only. | `packages/harness-bridge/src/agents/types.ts:7` |
| [`AgentIssue`](agents/types.ts.md#interface-AgentIssue) | type | ×4 | ×7 | What a person must know about an agent. `text` is one sentence, ready to show, without secrets. | `packages/harness-bridge/src/agents/types.ts:52-58` |
| [`GeneralAgent`](agents/types.ts.md#interface-GeneralAgent) | type | ×3 | ×2 |  | `packages/harness-bridge/src/agents/types.ts:12-20` |
| [`AgentLayers`](agents/types.ts.md#interface-AgentLayers) | type | ×2 | ×4 | All optional; an absent layer means: what the base has. `[]` is a value, not absence. | `packages/harness-bridge/src/agents/types.ts:23-39` |
| [`LayerRef`](agents/types.ts.md#interface-LayerRef) | type | ×2 | ×11 | Something named by a layer. | `packages/harness-bridge/src/agents/types.ts:42-49` |
| [`AgentRef`](agents/types.ts.md#interface-AgentRef) | type | ×1 | ×1 | `version`: null for an agent read live (the owner's files); else fixed, and the same ref always reads the same agent. | `packages/harness-bridge/src/agents/types.ts:10` |
| [`AgentRegistry`](agents/types.ts.md#interface-AgentRegistry) | type | ×1 | ×1 |  | `packages/harness-bridge/src/agents/types.ts:110-129` |
| [`AgentSource`](agents/types.ts.md#interface-AgentSource) | type | ×1 | ×1 | Where agents and named skills come from. Asked anew for every resolution: a source that needs a cache keeps its own. | `packages/harness-bridge/src/agents/types.ts:61-70` |
| [`LayerKind`](agents/types.ts.md#interface-LayerKind) | type | ×1 | ×2 | One kind of layer: how its value is checked and what it adds to a thread. | `packages/harness-bridge/src/agents/types.ts:73-82` |
| [`agentProblems`](agents/layerKinds.ts.md#interface-agentProblems) | function | ×1 | ×1 | Every problem that the agent's fields and built-in layers show by themselves, each naming its field. | `packages/harness-bridge/src/agents/layerKinds.ts:99-101` |
| [`agentRole`](agents/agentRole.ts.md#interface-agentRole) | function | ×1 | ×0 | Throws `PlaceError` for an agent that names no tools, a tool that is not built in, or any other layer. | `packages/harness-bridge/src/agents/agentRole.ts:15-38` |

**`AgentId`** · `packages/harness-bridge/src/agents/types.ts:7` · type · ×4 files · ×5 uses

```ts
export type AgentId
```

Opaque: `<source id>:<name in that source>`, e.g. `own:reviewer`. Compare with === only.

**`AgentIssue`** · `packages/harness-bridge/src/agents/types.ts:52-58` · type · ×4 files · ×7 uses

```ts
export type AgentIssue
```

What a person must know about an agent. `text` is one sentence, ready to show, without secrets.

**`GeneralAgent`** · `packages/harness-bridge/src/agents/types.ts:12-20` · type · ×3 files · ×2 uses

```ts
export type GeneralAgent
```

**`AgentLayers`** · `packages/harness-bridge/src/agents/types.ts:23-39` · type · ×2 files · ×4 uses

```ts
export type AgentLayers
```

All optional; an absent layer means: what the base has. `[]` is a value, not absence.

**`LayerRef`** · `packages/harness-bridge/src/agents/types.ts:42-49` · type · ×2 files · ×11 uses

```ts
export type LayerRef
```

Something named by a layer.

**`AgentRef`** · `packages/harness-bridge/src/agents/types.ts:10` · type · ×1 files · ×1 uses

```ts
export type AgentRef
```

`version`: null for an agent read live (the owner's files); else fixed, and the same ref always reads the same agent.

**`AgentRegistry`** · `packages/harness-bridge/src/agents/types.ts:110-129` · type · ×1 files · ×1 uses

```ts
export type AgentRegistry
```

**`AgentSource`** · `packages/harness-bridge/src/agents/types.ts:61-70` · type · ×1 files · ×1 uses

```ts
export type AgentSource
```

Where agents and named skills come from. Asked anew for every resolution: a source that needs a cache keeps its own.

**`LayerKind`** · `packages/harness-bridge/src/agents/types.ts:73-82` · type · ×1 files · ×2 uses

```ts
export type LayerKind<Value extends Json = Json>
```

One kind of layer: how its value is checked and what it adds to a thread.

**`agentProblems`** · `packages/harness-bridge/src/agents/layerKinds.ts:99-101` · function · ×1 files · ×1 uses

```ts
export function agentProblems(agent: UncheckedAgent): string[]
```

Every problem that the agent's fields and built-in layers show by themselves, each naming its field.

**`agentRole`** · `packages/harness-bridge/src/agents/agentRole.ts:15-38` · function · ×1 files · ×0 uses

```ts
export function agentRole(agent: GeneralAgent, { path, defaults, serverTools = {} }: AgentRoleOptions): Role
```

Throws `PlaceError` for an agent that names no tools, a tool that is not built in, or any other layer.
