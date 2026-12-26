# `packages/harness-bridge/src/agents/ownAgentSource.ts`

`ownAgentSource`: the owner's agents, one `<name>.md` per agent (contract `agent-definition`, "The owner's file…

## Directory

- [`packages/harness-bridge/src/agents/`](../agents.md)

## Imports

- [`packages/harness-bridge/src/agents/layerKinds.ts`](layerKinds.ts.md)
- [`packages/harness-bridge/src/agents/types.ts`](types.ts.md)
- [`packages/harness-bridge/src/contract.ts`](../contract.ts.md)
- [`packages/harness-bridge/src/places/layerFile.ts`](../places/layerFile.ts.md)
- [`packages/harness-bridge/src/places/types.ts`](../places/types.ts.md)
- [`packages/harness-bridge/src/skills/skills.ts`](../skills/skills.ts.md)

## Imported by

- [`packages/harness-bridge/src/index.ts`](../index.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`OwnAgentSourceOptions`](#interface-OwnAgentSourceOptions) | type | ×0 | ×0 | `directory`: the agents' folder, by default the owner's; `skillLibrary`: as `readSkill` takes it. | `packages/harness-bridge/src/agents/ownAgentSource.ts:28` |
| [`ownAgentSource`](#interface-ownAgentSource) | function | ×0 | ×0 |  | `packages/harness-bridge/src/agents/ownAgentSource.ts:30-56` |

<a id="interface-OwnAgentSourceOptions"></a>

**`OwnAgentSourceOptions`** · `packages/harness-bridge/src/agents/ownAgentSource.ts:28` · type · ×0 files · ×0 uses

```ts
export type OwnAgentSourceOptions
```

`directory`: the agents' folder, by default the owner's; `skillLibrary`: as `readSkill` takes it.

<a id="interface-ownAgentSource"></a>

**`ownAgentSource`** · `packages/harness-bridge/src/agents/ownAgentSource.ts:30-56` · function · ×0 files · ×0 uses

```ts
export function ownAgentSource(options: OwnAgentSourceOptions = {}): AgentSource
```
