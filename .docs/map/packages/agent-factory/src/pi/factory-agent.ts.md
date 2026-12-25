# `packages/agent-factory/src/pi/factory-agent.ts`

The first Pi extension of every factory agent: turns one Pi process into whichever role is assigned to it
Entry: Every factory agent's Pi process, loaded as its first extension

The factory keeps Pi processes warm and hands them from one agent to the next, so a process must be able to act as any role. This extension loads the tools of all roles at the start, shows and allows only those of the role currently assigned, and puts that assignment's system prompt in place. It also records failed tool calls and facts about model prices and context size that only the agent's own Pi knows.

Consumes:
- The role table: each role's visible tools, extension module and plan value
- The current assignment's role and system prompt, read at every event and call
- The tool result details of `context_prune` and `context_fold`, to notice a changed context

Provides:
- The refusal of every tool call outside the current role
- Several variants of tools and handlers behind one Pi, where only the current variant's run, and the answer whether a tool belongs to other variants only
- Run facts per session: model prices once per model, and each prune, fold and compaction with the context size before and after
- Failed tool calls in the plan's failure log, or in the factory home's without a plan store; a shell command that ran and exited non-zero is left out unless it is a probe such as `ls` of a missing path

Invariants:
- While loading, each tool name is registered in Pi once; the call picks the current role's implementation
- Without an assignment no tool is shown, and starting an agent throws
- A tool that only other roles' extensions registered is neither active nor declared, even when the role's list names it

State:
- In memory: context changes still waiting for the next model response that reports usage; what is left at shutdown is recorded without a size after
- In memory: which extension registered which tool name, while loading and later

Facts:
- The coder's and documenter's lists name `scout` for their engine threads; their Pi extension does not register it in a factory Pi, which is why it is hidden here
- Tools are hidden through the loadout step of a tool that cannot be called, so tools a later extension adds stay hidden too
- The definition Pi shows for a shared tool name is the first variant's; only `execute` differs by role. A role that needs its own schema registers again at `session_start`, which replaces the merged definition
- A `read` without a range gets offset 1, because a range is the only thing that exempts a read from the pi-rtk-optimizer extension's compaction
- A fold takes effect only with the next prompt, so its size after is not taken from the response that follows directly

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/agents/agent-roles.ts`](../agents/agent-roles.ts.md)
- [`packages/agent-factory/src/base/run-facts.ts`](../base/run-facts.ts.md)
- [`packages/agent-factory/src/pi/agent-values.ts`](agent-values.ts.md)
- [`packages/agent-factory/src/pi/tool.ts`](tool.ts.md)
- [`packages/agent-factory/src/stats/tool-failures.ts`](../stats/tool-failures.ts.md)
- [`packages/agent-factory/src/task/launch.ts`](../task/launch.ts.md)
- [`packages/agent-factory/src/task/tasks.ts`](../task/tasks.ts.md)

## Imported by

- [`packages/agent-factory/scripts/tool-sizes.ts`](../../scripts/tool-sizes.ts.md)
- [`packages/agent-factory/src/pi/reviewer-tool.ts`](reviewer-tool.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`registerVariants`](#interface-registerVariants) | function | ×1 | ×1 | Loads each variant's registrations into `pi` so that every tool name is registered once. | `packages/agent-factory/src/pi/factory-agent.ts:105-150` |
| [`default`](#interface-default) | function | ×0 | ×0 |  | `packages/agent-factory/src/pi/factory-agent.ts:152-214` |

<a id="interface-registerVariants"></a>

**`registerVariants`** · `packages/agent-factory/src/pi/factory-agent.ts:105-150` · function · ×1 files · ×1 uses

```ts
export function registerVariants<Variant extends string>(
  pi: ExtensionAPI,
  variants: readonly Variant[],
  current: () => Variant | undefined,
  load: (variant: Variant, variantPi: ExtensionAPI) => void,
): (toolName: string) => boolean
```

Loads each variant's registrations into `pi` so that every tool name is registered once.
- A call of a tool runs the variant `current()` names; a variant without that tool refuses the call
- A variant's event handlers run only while it is current
- A tool a variant registers after loading (at `session_start`) reaches `pi` as it is
- Returns whether a tool name is registered, but by other variants than the current one only

<a id="interface-default"></a>

**`default`** · `packages/agent-factory/src/pi/factory-agent.ts:152-214` · function · ×0 files · ×0 uses

```ts
export default async function (pi: ExtensionAPI)
```
