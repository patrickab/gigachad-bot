# `packages/agent-factory/src/agents/context-launcher.ts`

The one home of every role's initial context: the ordered parts of its system prompt and of its first message.

## Directory

- [`packages/agent-factory/src/agents/`](../agents.md)

## Imports

- [`packages/agent-factory/src/agents/agent-contexts.ts`](agent-contexts.ts.md)
- [`packages/agent-factory/src/agents/agent-roles.ts`](agent-roles.ts.md)
- [`packages/agent-factory/src/agents/prompts.ts`](prompts.ts.md)
- [`packages/agent-factory/src/answers.ts`](../answers.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/base/settings.ts`](../base/settings.ts.md)

## Imported by

- [`packages/agent-factory/src/agents/agent-roles.ts`](agent-roles.ts.md)
- [`packages/agent-factory/src/agents/context-map.ts`](context-map.ts.md)
- [`packages/agent-factory/src/agents/role-child.ts`](role-child.ts.md)
- [`packages/agent-factory/src/agents/scout-runner.ts`](scout-runner.ts.md)
- [`packages/agent-factory/src/plan/architect.ts`](../plan/architect.ts.md)
- [`packages/agent-factory/src/task/commit-writer.ts`](../task/commit-writer.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/ops.ts`](../task/ops.ts.md)
- [`packages/agent-factory/src/task/runner.ts`](../task/runner.ts.md)
- [`packages/agent-factory/src/task/thread-task.ts`](../task/thread-task.ts.md)
- [`packages/agent-factory/src/wave/orchestrator.ts`](../wave/orchestrator.ts.md)
- [`packages/agent-factory/src/wave/review-each.ts`](../wave/review-each.ts.md)
- [`packages/agent-factory/src/workspace/workspace-review-runner.ts`](../workspace/workspace-review-runner.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`compose`](#interface-compose) | function | ×9 | ×9 | The `role`'s system prompt and first message from `inputs`, and their parts. | `packages/agent-factory/src/agents/context-launcher.ts:139-149` |
| [`factParts`](#interface-factParts) | function | ×3 | ×3 | Recorded context parts as run-fact parts, each in exactly one kind. | `packages/agent-factory/src/agents/context-launcher.ts:126-128` |
| [`ContextInput`](#interface-ContextInput) | type | ×2 | ×2 | The named inputs a launcher supplies. | `packages/agent-factory/src/agents/context-launcher.ts:24-51` |
| [`threadBriefing`](#interface-threadBriefing) | function | ×2 | ×2 | The system parts of `parts` that are not role file text, joined: a thread's first-turn briefing; empty when none. | `packages/agent-factory/src/agents/context-launcher.ts:134-136` |
| [`ContextInputs`](#interface-ContextInputs) | type | ×1 | ×1 |  | `packages/agent-factory/src/agents/context-launcher.ts:58` |
| [`ContextPart`](#interface-ContextPart) | type | ×1 | ×11 |  | `packages/agent-factory/src/agents/context-launcher.ts:53-56` |

<a id="interface-compose"></a>

**`compose`** · `packages/agent-factory/src/agents/context-launcher.ts:139-149` · function · ×9 files · ×9 uses

```ts
export async function compose(role: ContextRole, inputs: ContextInputs): Promise<{ system: string; first: string; parts: ContextPartRecord[] }>
```

The `role`'s system prompt and first message from `inputs`, and their parts.

<a id="interface-factParts"></a>

**`factParts`** · `packages/agent-factory/src/agents/context-launcher.ts:126-128` · function · ×3 files · ×3 uses

```ts
export function factParts(parts: readonly ContextPartRecord[]): PromptPartInput[]
```

Recorded context parts as run-fact parts, each in exactly one kind.

<a id="interface-ContextInput"></a>

**`ContextInput`** · `packages/agent-factory/src/agents/context-launcher.ts:24-51` · type · ×2 files · ×2 uses

```ts
export type ContextInput
```

The named inputs a launcher supplies.

<a id="interface-threadBriefing"></a>

**`threadBriefing`** · `packages/agent-factory/src/agents/context-launcher.ts:134-136` · function · ×2 files · ×2 uses

```ts
export function threadBriefing(parts: readonly ContextPartRecord[]): string
```

The system parts of `parts` that are not role file text, joined: a thread's first-turn briefing; empty when none.

<a id="interface-ContextInputs"></a>

**`ContextInputs`** · `packages/agent-factory/src/agents/context-launcher.ts:58` · type · ×1 files · ×1 uses

```ts
export type ContextInputs
```

<a id="interface-ContextPart"></a>

**`ContextPart`** · `packages/agent-factory/src/agents/context-launcher.ts:53-56` · type · ×1 files · ×11 uses

```ts
export type ContextPart
```
