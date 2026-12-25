# `packages/agent-factory/src/agents/thread-agent.ts`

Turns a factory role and launch into what an engine thread starts with: model, prompt, tools, settings and shell guard.

An agent run as a thread of the engine should get what the same role gets in its own Pi process. The coder's task runner and the read-only roles' launcher call this at a thread's first start, and the engine keeps the definition for later runs.

Consumes:
- The role table's tools and the role's role file
- The configured extensions, reading tools and hidden tools of the machine's agent configuration
- The composed system prompt handed in by the launcher
- The factory's agents slice and the CPU weight of the factory's slice
- The thinking levels each model offers, as the engine's `harnesses()` lists them

Provides:
- The harness of the launch's tier, the model and a thinking level the model offers: the chosen one, else the next higher, else the next lower, none for a model without levels
- The thread's system prompt, tool limit, extensions, codemode switch, copied extension settings files and the keys it takes from the user's Pi settings
- The factory's agents slice as the slice of the thread's Pi process, so it yields a busy CPU to the user's programs
- The read-only shell guard as the first extension of a role that has a shell and does not edit
- The server tools a role's thread is granted, and the decision that ranges an unranged `read`

Facts:
- The engine refuses a thinking level a model does not list, while Pi moves it to one the model has; the level is therefore moved here, restating pi-ai's `clampThinkingLevel` because the factory's core imports no Pi package
- A model the engine does not offer keeps the chosen level, so the engine refuses it by name
- Making a thread's definition also asks for the factory slice's CPU weight (`holdFactoryCpuWeight`), which holds until logout; it is a weight only, no quota
- The engine passes the prompt as Pi's `--system-prompt`, which replaces Pi's default prompt with its tools list, tool rules and docs sections; a factory Pi process appends it to that default
- Of the `builtin:` extensions only codemode is carried over; `builtin:tool-search` is dropped
- Of the user's Pi `settings.json` only the listed keys that act on a headless run are copied (thinking, retry, compaction, network, images, codemode, shell); model, tools, resources and message delivery are decided elsewhere, so a new Pi setting does not reach threads until listed
- A thread keeps the definition it was created with, so one created by an earlier release gets no user settings and no slice
- The factory's own Pi extension is left out: its hooks, such as the reviewer's stubbing of old tool results, do not run in a thread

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
