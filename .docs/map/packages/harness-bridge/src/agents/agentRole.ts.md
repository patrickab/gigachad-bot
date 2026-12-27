# `packages/harness-bridge/src/agents/agentRole.ts`

`agentRole`: makes a `Role` that runs one agent with no base role below it, for `runRole`.

## Directory

- [`packages/harness-bridge/src/agents/`](../agents.md)

## Imports

- [`packages/harness-bridge/src/agents/types.ts`](types.ts.md)
- [`packages/harness-bridge/src/places/layerFile.ts`](../places/layerFile.ts.md)
- [`packages/harness-bridge/src/places/types.ts`](../places/types.ts.md)
- [`packages/harness-bridge/src/roles/role.ts`](../roles/role.ts.md)

## Imported by

- [`packages/harness-bridge/src/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`agentRole`](#interface-agentRole) | function | ×1 | ×0 | A role that runs `agent` alone. | `packages/harness-bridge/src/agents/agentRole.ts:19-42` |

<a id="interface-agentRole"></a>

**`agentRole`** · `packages/harness-bridge/src/agents/agentRole.ts:19-42` · function · ×1 files · ×0 uses

```ts
export function agentRole(agent: GeneralAgent, { path, defaults, serverTools = {} }: AgentRoleOptions): Role
```

A role that runs `agent` alone.
