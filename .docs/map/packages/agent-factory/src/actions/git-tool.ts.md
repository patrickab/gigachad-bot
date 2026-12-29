# `packages/agent-factory/src/actions/git-tool.ts`

The read-only git tool that lets an agent see history its file reading tools cannot

Consumes:
- The rules for which git commands are refused (`base/git-rules.ts`)

Provides:
- A `git` tool in the agent tool table that runs one command without a shell in the call's directory
- Refused commands run nothing; a non-zero exit answers as an error with stderr

Facts:
- Output is cut at 50,000 characters
- `GIT_OPTIONAL_LOCKS=0` keeps `git status` from refreshing the index

## Directory

- [`packages/agent-factory/src/actions/`](../actions.md)

## Imports

- [`packages/agent-factory/src/actions/agent-tools.ts`](agent-tools.ts.md)
- [`packages/agent-factory/src/base/agent-values.ts`](../base/agent-values.ts.md)
- [`packages/agent-factory/src/base/git-rules.ts`](../base/git-rules.ts.md)

## Imported by

- [`packages/agent-factory/src/actions/agent-tools.ts`](agent-tools.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`GIT_TOOL`](#interface-GIT_TOOL) | constant | ×1 | ×1 |  | `packages/agent-factory/src/actions/git-tool.ts:22-35` |

<a id="interface-GIT_TOOL"></a>

**`GIT_TOOL`** · `packages/agent-factory/src/actions/git-tool.ts:22-35` · constant · ×1 files · ×1 uses

```ts
export const GIT_TOOL: AgentTool
```
