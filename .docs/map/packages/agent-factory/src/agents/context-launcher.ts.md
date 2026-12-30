# `packages/agent-factory/src/agents/context-launcher.ts`

Builds every agent's system prompt and first message from its role's definition and declared parts.

Launchers only gather the inputs of an agent, such as its request, contracts and map. This module builds the system prompt from the owner's configured prompt files, then the prompt of the role's definition, then the parts the role table declares, and the first message from the declared parts. It also returns each part separately, so the launch can be recorded and its size broken down by kind.

Consumes:
- The role table's ordered parts
- The prompt of the role's definition (`agents/<role>.md`)
- Prompt files the agent configuration names per role, with a separate set for the fast lane
- Repository files such as `AGENTS.md`, read from the folder the agent runs in
- The user's story format, `~/.agents/prompts/story-format.md`

Provides:
- System prompt, first message and the record of each part, for any launch context
- A part about a tool the launch withholds is left out
- The kind of each part (map, contracts, system prompt, brief, other) for the run facts
- The text of the user's story format for whoever asks an agent for a text in it, null when the file is missing

Invariants:
- A configured prompt file that is missing, or a configuration key naming no role, fails the launch instead of giving an empty part
- An empty input leaves its part out, heading included
- The fast lane has a whole prompt of its own and reads no definition
- The module stays loadable by the scout runner and the coder's Pi: only `node:`, plain modules, the settings and packages

Facts:
- A faulty role definition fails the compose of every launch outside the fast lane
- A fixed text is identified by comparing its value with the prompts module's exports: a text that is no export throws
- A role without a fast-lane prompt throws when composed for the fast lane
- Bun reads HOME once at startup, so a test of the story format needs a process of its own

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-definitions.ts`](agent-definitions.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](agent-roles.ts.md)
- [`packages/agent-factory/src/agents/prompts.ts`](prompts.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)
- [`packages/agent-factory/src/base/util.ts`](../base/util.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/agent-roles.ts`](agent-roles.ts.md)
- [`packages/agent-factory/src/agents/context-map.ts`](context-map.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](role-child.ts.md)
- [`packages/agent-factory/src/agents/scout-runner.ts`](scout-runner.ts.md)
- [`packages/agent-factory/src/agents/thread-launch.ts`](thread-launch.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](../task/ops.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](../workspace/workspace-review-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`compose`](#interface-compose) | function | ×8 | ×8 | The `role`'s system prompt and first message from `inputs`, and their parts. | `packages/agent-factory/src/agents/context-launcher.ts:154-165` |
| [`ContextInput`](#interface-ContextInput) | type | ×2 | ×2 | The named inputs a launcher supplies. | `packages/agent-factory/src/agents/context-launcher.ts:34-62` |
| [`factParts`](#interface-factParts) | function | ×2 | ×2 | Recorded context parts as run-fact parts, each in exactly one kind. | `packages/agent-factory/src/agents/context-launcher.ts:149-151` |
| [`storyFormat`](#interface-storyFormat) | function | ×2 | ×2 | The text of `~/.agents/prompts/story-format.md`, null when the file is missing. | `packages/agent-factory/src/agents/context-launcher.ts:29-31` |
| [`ContextInputs`](#interface-ContextInputs) | type | ×1 | ×1 | `withheldTools`: the factory tools of the role's row this launch is not offered. | `packages/agent-factory/src/agents/context-launcher.ts:72` |
| [`ContextPart`](#interface-ContextPart) | type | ×1 | ×14 | `neededTool`: the factory tool the part is about; the part is left out of a launch that withholds it. | `packages/agent-factory/src/agents/context-launcher.ts:65-69` |

<a id="interface-compose"></a>

**`compose`** · `packages/agent-factory/src/agents/context-launcher.ts:154-165` · function · ×8 files · ×8 uses

```ts
export async function compose(role: ContextRole, inputs: ContextInputs): Promise<{ system: string; first: string; parts: ContextPartRecord[] }>
```

The `role`'s system prompt and first message from `inputs`, and their parts.

<a id="interface-ContextInput"></a>

**`ContextInput`** · `packages/agent-factory/src/agents/context-launcher.ts:34-62` · type · ×2 files · ×2 uses

```ts
export type ContextInput
```

The named inputs a launcher supplies.

<a id="interface-factParts"></a>

**`factParts`** · `packages/agent-factory/src/agents/context-launcher.ts:149-151` · function · ×2 files · ×2 uses

```ts
export function factParts(parts: readonly ContextPartRecord[]): PromptPart[]
```

Recorded context parts as run-fact parts, each in exactly one kind.

<a id="interface-storyFormat"></a>

**`storyFormat`** · `packages/agent-factory/src/agents/context-launcher.ts:29-31` · function · ×2 files · ×2 uses

```ts
export function storyFormat(): Promise<string | null>
```

The text of `~/.agents/prompts/story-format.md`, null when the file is missing.

<a id="interface-ContextInputs"></a>

**`ContextInputs`** · `packages/agent-factory/src/agents/context-launcher.ts:72` · type · ×1 files · ×1 uses

```ts
export type ContextInputs
```

`withheldTools`: the factory tools of the role's row this launch is not offered.

<a id="interface-ContextPart"></a>

**`ContextPart`** · `packages/agent-factory/src/agents/context-launcher.ts:65-69` · type · ×1 files · ×14 uses

```ts
export type ContextPart
```

`neededTool`: the factory tool the part is about; the part is left out of a launch that withholds it.
