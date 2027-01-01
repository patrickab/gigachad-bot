# `packages/agent-factory/src/agents/thread-agent.ts`

Turns a factory role and launch into what an engine thread starts with: model, prompt, tools and settings.

Every factory agent runs as a thread of the agent engine. The coder's task runner and the read-only roles' launcher call this at a thread's first start, and the engine keeps the definition for later runs.

Consumes:
- The role's definition (`agents/<role>.md`), which gives the built-in tools
- The role table's tools
- The configured extensions, reading tools and hidden tools of the machine's agent configuration
- The composed system prompt handed in by the launcher
- The factory's agents slice and the CPU weight of the factory's slice
- The thinking levels each model offers, as the engine's `harnesses()` lists them

Provides:
- The role a thread starts from, built from its definition with the role's server tools less those a launch withholds; a faulty definition throws `PlaceError`
- The harness (`pi-bare`, the only one the Pi engine serves), the model and a thinking level the model offers: the chosen one, else the next higher, else the next lower, none for a model without levels
- The thread's system prompt, tool limit, extensions, codemode switch, copied extension settings files and the keys it takes from the user's Pi settings
- The factory's agents slice as the slice of the thread's Pi process, so it yields a busy CPU to the user's programs
- The switch `withholdsSecrets`, so the thread's shell commands find only the variables harness-bridge's allow-list hands on, while its Pi process keeps all of them
- `pi/thread-shell.ts` as the first extension of a role that has a shell and does not edit, so its commands find the agent's values
- The server tools a role's thread is granted, and the decision that ranges an unranged `read`

Facts:
- The tool limit is built from the server tools handed in, by default the role's, so a tool withheld from the grant is not listed in it
- The role built here has no default harness or model: `startThread` gives every thread those of its launch
- The engine refuses a thinking level a model does not list, while Pi moves it to one the model has; the level is therefore moved here, restating pi-ai's `clampThinkingLevel` because the factory's core imports no Pi package
- A model the engine does not offer keeps the chosen level, so the engine refuses it by name
- Making a thread's definition also asks for the factory slice's CPU weight (`holdFactoryCpuWeight`), which holds until logout; it is a weight only, no quota
- The engine passes the prompt as Pi's `--system-prompt`, which replaces Pi's default prompt with its tools list, tool rules and docs sections
- Of the `builtin:` extensions only codemode is carried over; `builtin:tool-search` is dropped
- Of the user's Pi `settings.json` only the listed keys that act on a headless run are copied (thinking, retry, compaction, network, images, codemode, shell); model, tools, resources and message delivery are decided elsewhere, so a new Pi setting does not reach threads until listed
- A thread keeps the definition it was created with, so one created by an earlier release gets no user settings, no slice and no withholding of secrets

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/agent-definitions.ts`](agent-definitions.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](agent-roles.ts.md)
- [`packages/agent-factory/src/agents/tool-server.ts`](tool-server.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/control-group.ts`](../base/control-group.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/spawn.ts`](../base/spawn.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/role-child.ts`](role-child.ts.md)
- [`packages/agent-factory/src/agents/thread-launch.ts`](thread-launch.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`loadThreadRole`](#interface-loadThreadRole) | function | ×2 | ×3 | The role a thread of `role` starts from: its definition with the role's server tools less `withheldTools`; throws… | `packages/agent-factory/src/agents/thread-agent.ts:79-85` |
| [`rangedReadDecision`](#interface-rangedReadDecision) | function | ×2 | ×2 | Allows a call, an unranged `read` ranged from the file start. | `packages/agent-factory/src/agents/thread-agent.ts:73-76` |
| [`threadAgent`](#interface-threadAgent) | function | ×1 | ×1 | Makes a thread's definition that of the factory's `role` with `systemPrompt` and the granted `serverTools`. | `packages/agent-factory/src/agents/thread-agent.ts:108-112` |
| [`threadModel`](#interface-threadModel) | function | ×1 | ×1 | The harness, model and thinking level a thread of `agent` starts with. | `packages/agent-factory/src/agents/thread-agent.ts:88-97` |

<a id="interface-loadThreadRole"></a>

**`loadThreadRole`** · `packages/agent-factory/src/agents/thread-agent.ts:79-85` · function · ×2 files · ×3 uses

```ts
export function loadThreadRole(role: AgentRole, withheldTools?: readonly string[]): Role
```

The role a thread of `role` starts from: its definition with the role's server tools less `withheldTools`; throws `PlaceError` for a faulty one.

<a id="interface-rangedReadDecision"></a>

**`rangedReadDecision`** · `packages/agent-factory/src/agents/thread-agent.ts:73-76` · function · ×2 files · ×2 uses

```ts
export function rangedReadDecision(call: ToolCallRequest): ToolDecision
```

Allows a call, an unranged `read` ranged from the file start.

<a id="interface-threadAgent"></a>

**`threadAgent`** · `packages/agent-factory/src/agents/thread-agent.ts:108-112` · function · ×1 files · ×1 uses

```ts
export async function threadAgent(role: AgentRole, systemPrompt: string, serverTools: readonly string[] = threadServerTools(role)): Promise<(agent: AgentDefinition) => AgentDefinition>
```

Makes a thread's definition that of the factory's `role` with `systemPrompt` and the granted `serverTools`.

<a id="interface-threadModel"></a>

**`threadModel`** · `packages/agent-factory/src/agents/thread-agent.ts:88-97` · function · ×1 files · ×1 uses

```ts
export async function threadModel(engine: Pick<Engine, "harnesses">, agent: AgentLaunch): Promise<{ harness: HarnessId; model: ModelId; thinking?: ThinkingLevel }>
```

The harness, model and thinking level a thread of `agent` starts with.
