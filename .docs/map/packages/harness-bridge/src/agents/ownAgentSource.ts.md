# `packages/harness-bridge/src/agents/ownAgentSource.ts`

Reads the owner's agent files, one markdown file per agent, and offers them as a source of agents.

Consumes:
- Agent files, by default under `~/.os/chezmoi/dot_agents/agents`
- The owner's skill library for skills agents name
- The check of an agent and the frontmatter split

Provides:
- An agent source with id `own` without versions
- A synchronous read of one agent file from any path

Facts:
- Everything is read anew at every call
- Listing logs and leaves out a broken file; reading that agent rejects with all its problems
- Short forms of model, skills and connectors are expanded, and a key without a value counts as absent
- File names must be lower case letters, digits and `-`, else the file is ignored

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
| [`OwnAgentSourceOptions`](#interface-OwnAgentSourceOptions) | type | ×0 | ×0 | `directory`: the agents' folder, by default the owner's; `skillLibrary`: as `readSkill` takes it. | `packages/harness-bridge/src/agents/ownAgentSource.ts:30` |
| [`loadAgentFile`](#interface-loadAgentFile) | function | ×0 | ×0 | The agent of one file in the owner's file format. | `packages/harness-bridge/src/agents/ownAgentSource.ts:33-45` |
| [`ownAgentSource`](#interface-ownAgentSource) | function | ×0 | ×0 |  | `packages/harness-bridge/src/agents/ownAgentSource.ts:47-73` |

<a id="interface-OwnAgentSourceOptions"></a>

**`OwnAgentSourceOptions`** · `packages/harness-bridge/src/agents/ownAgentSource.ts:30` · type · ×0 files · ×0 uses

```ts
export type OwnAgentSourceOptions
```

`directory`: the agents' folder, by default the owner's; `skillLibrary`: as `readSkill` takes it.

<a id="interface-loadAgentFile"></a>

**`loadAgentFile`** · `packages/harness-bridge/src/agents/ownAgentSource.ts:33-45` · function · ×0 files · ×0 uses

```ts
export function loadAgentFile(path: string): GeneralAgent
```

The agent of one file in the owner's file format.

<a id="interface-ownAgentSource"></a>

**`ownAgentSource`** · `packages/harness-bridge/src/agents/ownAgentSource.ts:47-73` · function · ×0 files · ×0 uses

```ts
export function ownAgentSource(options: OwnAgentSourceOptions = {}): AgentSource
```
