# `packages/agent-factory/src/agents/agent-definitions.ts`

The definitions of the factory's agents: `agents/<role>.md` at the root of the repository or release this module runs…

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/agent-roles.ts`](agent-roles.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/agent-roles.ts`](agent-roles.ts.md)
- [`packages/agent-factory/src/agents/context-launcher.ts`](context-launcher.ts.md)
- [`packages/agent-factory/src/agents/subagents.ts`](subagents.ts.md)
- [`packages/agent-factory/src/agents/thread-agent.ts`](thread-agent.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`agentDefinition`](#interface-agentDefinition) | function | ×4 | ×10 | The definition of `role`, read once per process, at the first call for that role. | `packages/agent-factory/src/agents/agent-definitions.ts:22-35` |
| [`agentDefinitionPath`](#interface-agentDefinitionPath) | constant | ×2 | ×2 |  | `packages/agent-factory/src/agents/agent-definitions.ts:19` |

<a id="interface-agentDefinition"></a>

**`agentDefinition`** · `packages/agent-factory/src/agents/agent-definitions.ts:22-35` · function · ×4 files · ×10 uses

```ts
export function agentDefinition(role: AgentRole): AgentDefinition
```

The definition of `role`, read once per process, at the first call for that role.

<a id="interface-agentDefinitionPath"></a>

**`agentDefinitionPath`** · `packages/agent-factory/src/agents/agent-definitions.ts:19` · constant · ×2 files · ×2 uses

```ts
export const agentDefinitionPath
```
