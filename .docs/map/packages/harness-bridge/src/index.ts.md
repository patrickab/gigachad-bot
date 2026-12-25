# `packages/harness-bridge/src/index.ts`

Main entry of harness-bridge: what apps import to describe, configure and run agents, without any engine.
Entry: Main entry of the package: the engine contract with the role, place and skill API

Gathers the engine contract, the role files, the places (layered agent config) and the user's skill library under one import. The Pi engine, the tool server kit and the conformance suite have entries of their own, so importing this one does not bring an engine in.

Consumes:
- The package's contract, role, place and skill modules, which it only passes on

Provides:
- The import path `harness-bridge` for gigachad-bot and agent-factory
- Reading a repository's default branch and a file as committed there, also exported although the header comment does not name it

Invariants:
- No engine code is exported here; the Pi extras, their completion and the lookup of Pi's agent dir are the accepted exception

Facts:
- The contract, role and skill modules and two place modules (the place types and the lookup of Pi's agent dir) are passed on whole, so any new export in them becomes public API at once
- The place resolver, the completion of Pi extras and the committed-file helpers are exported by name: a new export in those files stays internal until it is added here
- Modules inside the package import their types from this entry too, by the package's own name

## Directory

- [`packages/harness-bridge/src/`](../src.md)

## Imports

- [`packages/harness-bridge/src/contract.ts`](contract.ts.md)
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
| [`completedDefinition`](places/piExtras.ts.md#interface-completedDefinition) | re-export | ×0 | ×0 | from packages/harness-bridge/src/places/piExtras.ts | `packages/harness-bridge/src/index.ts:12` |
| [`copiedAgentDirFiles`](places/piExtras.ts.md#interface-copiedAgentDirFiles) | re-export | ×0 | ×0 | from packages/harness-bridge/src/places/piExtras.ts | `packages/harness-bridge/src/index.ts:12` |
| [`defaultBranch`](places/projectFile.ts.md#interface-defaultBranch) | re-export | ×0 | ×0 | from packages/harness-bridge/src/places/projectFile.ts | `packages/harness-bridge/src/index.ts:15` |
| [`readCommittedFile`](places/projectFile.ts.md#interface-readCommittedFile) | re-export | ×0 | ×0 | from packages/harness-bridge/src/places/projectFile.ts | `packages/harness-bridge/src/index.ts:15` |
| [`resolvePlace`](places/resolvePlace.ts.md#interface-resolvePlace) | re-export | ×0 | ×0 | from packages/harness-bridge/src/places/resolvePlace.ts | `packages/harness-bridge/src/index.ts:13` |

<a id="interface-completedDefinition"></a>

**`completedDefinition`** · `packages/harness-bridge/src/index.ts:12` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/places/piExtras.ts`](places/piExtras.ts.md#interface-completedDefinition)

<a id="interface-copiedAgentDirFiles"></a>

**`copiedAgentDirFiles`** · `packages/harness-bridge/src/index.ts:12` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/places/piExtras.ts`](places/piExtras.ts.md#interface-copiedAgentDirFiles)

<a id="interface-defaultBranch"></a>

**`defaultBranch`** · `packages/harness-bridge/src/index.ts:15` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/places/projectFile.ts`](places/projectFile.ts.md#interface-defaultBranch)

<a id="interface-readCommittedFile"></a>

**`readCommittedFile`** · `packages/harness-bridge/src/index.ts:15` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/places/projectFile.ts`](places/projectFile.ts.md#interface-readCommittedFile)

<a id="interface-resolvePlace"></a>

**`resolvePlace`** · `packages/harness-bridge/src/index.ts:13` · re-export · ×0 files · ×0 uses

Defined in [`packages/harness-bridge/src/places/resolvePlace.ts`](places/resolvePlace.ts.md#interface-resolvePlace)
