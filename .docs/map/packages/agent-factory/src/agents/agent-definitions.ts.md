# `packages/agent-factory/src/agents/agent-definitions.ts`

Loads and checks the definition file of each factory agent role, which says what that agent is and which tools it has.

The definitions are the `agents/<role>.md` files at the root of the repository or release the code runs from, in harness-bridge's agent file format. The factory adds its own protocol and tools on top of them elsewhere.

Consumes:
- `agents/<role>.md`, found four folders above this module, so a release runs with its own definitions
- harness-bridge's loader of agent files

Provides:
- A role's definition, read and checked at the first call for that role and cached per process
- A `PlaceError` when the file's name field differs from the role or it names no tools
- The path of a role's definition file

Invariants:
- No definition is read while a module loads: every Pi session loads the factory's role table, so one faulty file would stop them all instead of its own role's threads
- At run time it imports only node built-ins and the entry `harness-bridge`, since Pi sessions load it at their start

State:
- Successfully checked definitions, in memory; a failed one is read again at the next call

Facts:
- harness-bridge's loader checks neither the file's name against the role nor that tools are named: this module does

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
