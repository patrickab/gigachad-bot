# `packages/harness-bridge/src/agents/agentRole.ts`

Makes a role that runs one agent without a base role below it.

An application that ships its own agents runs them this way, with the harness and model it passes.

Consumes:
- An agent and the check of a role's tool list

Provides:
- A role for the role runner

Invariants:
- Nothing of the agent is left out silently: an agent that names no tools, a tool that is not built in, or any layer beside tools is refused

Facts:
- Absent `tools` are refused because without a base role they would mean no tools at all

## Directory

- [`packages/harness-bridge/src/agents/`](../agents.md)

## Imports

- [`packages/harness-bridge/src/agents/types.ts`](types.ts.md)
- [`packages/harness-bridge/src/places/layerFile.ts`](../places/layerFile.ts.md)
- [`packages/harness-bridge/src/places/types.ts`](../places/types.ts.md)
- [`packages/harness-bridge/src/roles/role.ts`](../roles/role.ts.md)

## Imported by

- [`packages/harness-bridge/src/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`agentRole`](#interface-agentRole) | function | ×1 | ×0 | Throws `PlaceError` for an agent that names no tools, a tool that is not built in, or any other layer. | `packages/harness-bridge/src/agents/agentRole.ts:15-38` |

<a id="interface-agentRole"></a>

**`agentRole`** · `packages/harness-bridge/src/agents/agentRole.ts:15-38` · function · ×1 files · ×0 uses

```ts
export function agentRole(agent: GeneralAgent, { path, defaults, serverTools = {} }: AgentRoleOptions): Role
```

Throws `PlaceError` for an agent that names no tools, a tool that is not built in, or any other layer.
