# `packages/harness-bridge/src/index.ts`

Main entry of harness-bridge: what apps import to describe, configure and run agents, without any engine.
Entry: Main entry of the package: engine contract, agents, roles, places, skills, connectors, library and login kinds

Gathers the engine contract, agents and their registry, one agent file and the role that runs its agent alone, role files, places (layered agent config), the user's skill library, the connector definition, making a connector from an address, the shape of its logins and what connectors add to agents and to the sign-in flow, the library of installed items and the login kinds (what anything needing a login offers to one sign-in flow) under one import. The Pi engine, the tool server kit and the conformance suite have entries of their own, so importing this one does not bring an engine in.

Consumes:
- The package's contract, agent, connector, library, role, place, skill and login modules, which it only passes on

Provides:
- The import path `harness-bridge` for gigachad-bot and agent-factory
- Reading a repository's default branch and a file as committed there, also exported although the header comment does not name it

Invariants:
- No engine code is exported here; the Pi extras, their completion and the lookup of Pi's agent dir are the accepted exception

Facts:
- The contract, agent type, own agent source, agent registry, connector, connector login, connector kind, library type, role, skill and login modules and two place modules (the place types and the lookup of Pi's agent dir) are passed on whole, so any new export in them becomes public API at once
- The built-in agent layer kinds are not exported: they stay internal to the agent modules
- `agentRole`, `connectorAt`, the library's `openLibrary`, the place resolver, the completion of Pi extras and the committed-file helpers are exported by name: a new export in those files stays internal until it is added here

## Directory

- [`packages/harness-bridge/src/`](../src.md)

## Imports

- [`packages/harness-bridge/src/agents/agentRole.ts`](agents/agentRole.ts.md)
- [`packages/harness-bridge/src/agents/ownAgentSource.ts`](agents/ownAgentSource.ts.md)
- [`packages/harness-bridge/src/agents/registry.ts`](agents/registry.ts.md)
- [`packages/harness-bridge/src/agents/types.ts`](agents/types.ts.md)
- [`packages/harness-bridge/src/connectors/connector.ts`](connectors/connector.ts.md)
- [`packages/harness-bridge/src/connectors/connectorAt.ts`](connectors/connectorAt.ts.md)
- [`packages/harness-bridge/src/connectors/connectorKinds.ts`](connectors/connectorKinds.ts.md)
- [`packages/harness-bridge/src/connectors/connectorLogins.ts`](connectors/connectorLogins.ts.md)
- [`packages/harness-bridge/src/contract.ts`](contract.ts.md)
- [`packages/harness-bridge/src/library/library.ts`](library/library.ts.md)
- [`packages/harness-bridge/src/library/types.ts`](library/types.ts.md)
- [`packages/harness-bridge/src/logins/logins.ts`](logins/logins.ts.md)
- [`packages/harness-bridge/src/places/piAgentDir.ts`](places/piAgentDir.ts.md)
- [`packages/harness-bridge/src/places/piExtras.ts`](places/piExtras.ts.md)
- [`packages/harness-bridge/src/places/projectFile.ts`](places/projectFile.ts.md)
- [`packages/harness-bridge/src/places/resolvePlace.ts`](places/resolvePlace.ts.md)
- [`packages/harness-bridge/src/places/types.ts`](places/types.ts.md)
- [`packages/harness-bridge/src/roles/loadRole.ts`](roles/loadRole.ts.md)
- [`packages/harness-bridge/src/roles/role.ts`](roles/role.ts.md)
- [`packages/harness-bridge/src/roles/runRole.ts`](roles/runRole.ts.md)
- [`packages/harness-bridge/src/skills/skills.ts`](skills/skills.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`agentRole`](agents/agentRole.ts.md#interface-agentRole) | re-export | ×0 | ×0 | from packages/harness-bridge/src/agents/agentRole.ts | `packages/harness-bridge/src/index.ts:9` |
| [`completedDefinition`](places/piExtras.ts.md#interface-completedDefinition) | re-export | ×0 | ×0 | from packages/harness-bridge/src/places/piExtras.ts | `packages/harness-bridge/src/index.ts:22` |
| [`connectorAt`](connectors/connectorAt.ts.md#interface-connectorAt) | re-export | ×0 | ×0 | from packages/harness-bridge/src/connectors/connectorAt.ts | `packages/harness-bridge/src/index.ts:12` |
| [`copiedAgentDirFiles`](places/piExtras.ts.md#interface-copiedAgentDirFiles) | re-export | ×0 | ×0 | from packages/harness-bridge/src/places/piExtras.ts | `packages/harness-bridge/src/index.ts:22` |
| [`defaultBranch`](places/projectFile.ts.md#interface-defaultBranch) | re-export | ×0 | ×0 | from packages/harness-bridge/src/places/projectFile.ts | `packages/harness-bridge/src/index.ts:26` |
| [`openLibrary`](library/library.ts.md#interface-openLibrary) | re-export | ×0 | ×0 | from packages/harness-bridge/src/library/library.ts | `packages/harness-bridge/src/index.ts:16` |
| [`readCommittedFile`](places/projectFile.ts.md#interface-readCommittedFile) | re-export | ×0 | ×0 | from packages/harness-bridge/src/places/projectFile.ts | `packages/harness-bridge/src/index.ts:26` |
| [`resolvePlace`](places/resolvePlace.ts.md#interface-resolvePlace) | re-export | ×0 | ×0 | from packages/harness-bridge/src/places/resolvePlace.ts | `packages/harness-bridge/src/index.ts:23` |

<a id="interface-agentRole"></a>

**`agentRole`** · `packages/harness-bridge/src/index.ts:9` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/agents/agentRole.ts`](agents/agentRole.ts.md#interface-agentRole)

<a id="interface-completedDefinition"></a>

**`completedDefinition`** · `packages/harness-bridge/src/index.ts:22` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/places/piExtras.ts`](places/piExtras.ts.md#interface-completedDefinition)

<a id="interface-connectorAt"></a>

**`connectorAt`** · `packages/harness-bridge/src/index.ts:12` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/connectors/connectorAt.ts`](connectors/connectorAt.ts.md#interface-connectorAt)

<a id="interface-copiedAgentDirFiles"></a>

**`copiedAgentDirFiles`** · `packages/harness-bridge/src/index.ts:22` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/places/piExtras.ts`](places/piExtras.ts.md#interface-copiedAgentDirFiles)

<a id="interface-defaultBranch"></a>

**`defaultBranch`** · `packages/harness-bridge/src/index.ts:26` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/places/projectFile.ts`](places/projectFile.ts.md#interface-defaultBranch)

<a id="interface-openLibrary"></a>

**`openLibrary`** · `packages/harness-bridge/src/index.ts:16` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/library/library.ts`](library/library.ts.md#interface-openLibrary)

<a id="interface-readCommittedFile"></a>

**`readCommittedFile`** · `packages/harness-bridge/src/index.ts:26` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/places/projectFile.ts`](places/projectFile.ts.md#interface-readCommittedFile)

<a id="interface-resolvePlace"></a>

**`resolvePlace`** · `packages/harness-bridge/src/index.ts:23` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/places/resolvePlace.ts`](places/resolvePlace.ts.md#interface-resolvePlace)
