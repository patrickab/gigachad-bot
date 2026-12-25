# `packages/agent-factory/src/pi/git-tool.ts`

A read-only git tool for agents that explore code and must not alter its history.

Scouts, the agents that explore a repository without changing it, need its history but must not alter it. The tool runs one git command without a shell after the read-only guard's git rule has passed it.

Consumes:
- The git arguments as a list, run in the call's working directory with the agent's values in the environment
- The rule of `read-only-bash.ts` deciding which git commands only read

Provides:
- The `git` tool for Pi agents and engine threads, its output cut at a fixed length

Facts:
- Optional locks are switched off so that `git status` does not refresh the index

## Directory

- [`packages/agent-factory/src/pi/`](../pi.md)

## Imports

- [`packages/agent-factory/src/pi/agent-tools.ts`](agent-tools.ts.md)
- [`packages/agent-factory/src/pi/agent-values.ts`](agent-values.ts.md)
- [`packages/agent-factory/src/pi/read-only-bash.ts`](read-only-bash.ts.md)

## Imported by

- [`packages/agent-factory/src/pi/agent-tools.ts`](agent-tools.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`GIT_TOOL`](#interface-GIT_TOOL) | constant | ×1 | ×1 |  | `packages/agent-factory/src/pi/git-tool.ts:22-37` |

<a id="interface-GIT_TOOL"></a>

**`GIT_TOOL`** · `packages/agent-factory/src/pi/git-tool.ts:22-37` · constant · ×1 files · ×1 uses

```ts
export const GIT_TOOL: AgentTool
```
