# `packages/agent-factory/src/agents/thread-agent.ts`

What a factory agent run as an engine thread starts with (contract factory-thread-agents): what its Pi process gets, in…

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/agent-roles.ts`](agent-roles.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](tool-server.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/role-child.ts`](role-child.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`rangedReadDecision`](#interface-rangedReadDecision) | function | ×2 | ×2 | Allows a call, an unranged `read` ranged from the file start. | `packages/agent-factory/src/agents/thread-agent.ts:36-39` |
| [`threadAgent`](#interface-threadAgent) | function | ×2 | ×2 | Makes the definition of a thread of `roleFile` that of the factory's `role` with `systemPrompt`. | `packages/agent-factory/src/agents/thread-agent.ts:42-46` |

<a id="interface-rangedReadDecision"></a>

**`rangedReadDecision`** · `packages/agent-factory/src/agents/thread-agent.ts:36-39` · function · ×2 files · ×2 uses

```ts
export function rangedReadDecision(call: ToolCallRequest): ToolDecision
```

Allows a call, an unranged `read` ranged from the file start.

<a id="interface-threadAgent"></a>

**`threadAgent`** · `packages/agent-factory/src/agents/thread-agent.ts:42-46` · function · ×2 files · ×2 uses

```ts
export async function threadAgent(role: AgentRole, systemPrompt: string, roleFile: Role): Promise<(agent: AgentDefinition) => AgentDefinition>
```

Makes the definition of a thread of `roleFile` that of the factory's `role` with `systemPrompt`.
