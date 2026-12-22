# `pi-host/src/engine/roleDefinition.ts`

Resolves a role thread's place through harness-bridge and completes its agent definition and tool grants.

harness-bridge's resolvePlace merges the global place file, the role file picked by name from the roles folder, the workspace repository's committed project place file and the thread's deviations; this file adds what harness-bridge leaves to the caller: skills-folder expansion, absolute Pi extension paths, agent-dir file copies and the tool-server grants. Used at thread start, import, the resolve route and the turn-start refresh.

Consumes:
- harness-bridge resolvePlace, piAgentDir, PlaceError, RoleError (contract places)
- roles/<name>.role.md under the roles folder; the global place file path from PlaceOptions
- ToolServer.issue for serverTools.gigachad, FactoryGrants.issue for serverTools.factory (grantedAgent only)
- files of the user's Pi agent dir (piAgentDir) for agentDirCopies

Provides:
- resolveThreadPlace(workspace, role, deviations, {rolesDirectory, globalPlaceFile?}) -> ResolvedPlace
- parseDeviations: the contract's Deviations shape {harness?, model?, thinking?, hide?: {tools?}} checked
- placeSetup(place, toolServer?) -> {agent without grants, gigachadTools?, factoryTools?}
- grantedAgent(setup, role, toolServer, factoryGrants) -> {agent with grant MCP entries, grants}
- Deviations, ThreadConfig ({role, deviations}), PlaceOptions types; expandedSkills; ROLES_DIRECTORY

Invariants:
- Every file is read anew on every call; nothing is cached
- PlaceError/RoleError and deviations with any other key become EngineError invalid_input naming the file or field
- A resolved server other than the running tool server or `factory` fails invalid_input
- A relative Pi extension path resolves against the folder of the layer that listed it, found by provenance (field extras.extensions, item with ~ expanded); a relative path no file listed fails
- agentDirCopies becomes agentDirFiles read from piAgentDir(); a missing path is skipped, any other read failure fails invalid_input
- grantedAgent issues the factory grant first, then gigachad's; their MCP entries follow the place's own, gigachad's first

Facts:
- No implicit workspace AGENTS.md: a place file must list workspace:AGENTS.md

## Directory

- [`pi-host/src/engine/`](../engine.md)

## Imports

- [`pi-host/src/engine/factoryGrants.ts`](factoryGrants.ts.md)
- [`pi-host/src/json.ts`](../json.ts.md)

## Imported by

- [`pi-host/src/engine/index.ts`](index.ts.md)
- [`pi-host/src/engine/threadSetup.ts`](threadSetup.ts.md)
- [`pi-host/src/tools/backend.ts`](../tools/backend.ts.md)
- [`pi-host/src/tools/host.ts`](../tools/host.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlaceOptions`](#interface-PlaceOptions) | type | ×2 | ×2 | Where places are read from: role files in `rolesDirectory`; the global place file at `globalPlaceFile` (undefined:… | `pi-host/src/engine/roleDefinition.ts:63` |
| [`ROLES_DIRECTORY`](#interface-ROLES_DIRECTORY) | constant | ×2 | ×2 | The repository's `roles/` folder. | `pi-host/src/engine/roleDefinition.ts:44` |
| [`ThreadConfig`](#interface-ThreadConfig) | type | ×2 | ×4 | A thread's record in the backend: its role name and deviations. | `pi-host/src/engine/roleDefinition.ts:57` |
| [`parseDeviations`](#interface-parseDeviations) | function | ×2 | ×4 | `value` checked as deviations; absent is none. | `pi-host/src/engine/roleDefinition.ts:85-96` |
| [`placeSetup`](#interface-placeSetup) | function | ×2 | ×3 | The definition `place` stands for without grants, its server names checked against `toolServer`. | `pi-host/src/engine/roleDefinition.ts:115-127` |
| [`resolveThreadPlace`](#interface-resolveThreadPlace) | function | ×2 | ×4 | The place of a thread in `workspace` with role `roleName` and `deviations`. | `pi-host/src/engine/roleDefinition.ts:69-82` |
| [`Deviations`](#interface-Deviations) | type | ×1 | ×1 | A thread's deviations from its places (contract thread-config), stored by the backend with the thread's role. | `pi-host/src/engine/roleDefinition.ts:54` |
| [`grantedAgent`](#interface-grantedAgent) | function | ×1 | ×2 | `setup`'s definition with a fresh grant per server it lists, issued for `role`. | `pi-host/src/engine/roleDefinition.ts:130-142` |
| [`PlaceSetup`](#interface-PlaceSetup) | type | ×0 | ×0 | A place's agent definition without server grants, and the tools it lists on pi-host's and agent-factory's servers. | `pi-host/src/engine/roleDefinition.ts:66` |
| [`expandedSkills`](#interface-expandedSkills) | function | ×0 | ×0 | The skills with every listed skills folder (a folder without its own `SKILL.md`, as `~/.pi/agent/skills`) replaced by… | `pi-host/src/engine/roleDefinition.ts:148-161` |

<a id="interface-PlaceOptions"></a>

**`PlaceOptions`** · `pi-host/src/engine/roleDefinition.ts:63` · type · ×2 files · ×2 uses

```ts
export type PlaceOptions
```

Where places are read from: role files in `rolesDirectory`; the global place file at `globalPlaceFile`
(undefined: harness-bridge's default `~/.config/agents/place.md`; null: no global layer).

<a id="interface-ROLES_DIRECTORY"></a>

**`ROLES_DIRECTORY`** · `pi-host/src/engine/roleDefinition.ts:44` · constant · ×2 files · ×2 uses

```ts
export const ROLES_DIRECTORY
```

The repository's `roles/` folder.

<a id="interface-ThreadConfig"></a>

**`ThreadConfig`** · `pi-host/src/engine/roleDefinition.ts:57` · type · ×2 files · ×4 uses

```ts
export type ThreadConfig
```

A thread's record in the backend: its role name and deviations.

<a id="interface-parseDeviations"></a>

**`parseDeviations`** · `pi-host/src/engine/roleDefinition.ts:85-96` · function · ×2 files · ×4 uses

```ts
export function parseDeviations(value: unknown): Deviations
```

`value` checked as deviations; absent is none.

<a id="interface-placeSetup"></a>

**`placeSetup`** · `pi-host/src/engine/roleDefinition.ts:115-127` · function · ×2 files · ×3 uses

```ts
export async function placeSetup(place: ResolvedPlace, toolServer?: ToolServer): Promise<PlaceSetup>
```

The definition `place` stands for without grants, its server names checked against `toolServer`.

<a id="interface-resolveThreadPlace"></a>

**`resolveThreadPlace`** · `pi-host/src/engine/roleDefinition.ts:69-82` · function · ×2 files · ×4 uses

```ts
export async function resolveThreadPlace(
  workspace: string,
  roleName: unknown,
  deviations: Deviations,
  options: PlaceOptions,
): Promise<ResolvedPlace>
```

The place of a thread in `workspace` with role `roleName` and `deviations`.

<a id="interface-Deviations"></a>

**`Deviations`** · `pi-host/src/engine/roleDefinition.ts:54` · type · ×1 files · ×1 uses

```ts
export type Deviations
```

A thread's deviations from its places (contract thread-config), stored by the backend with the thread's role.

<a id="interface-grantedAgent"></a>

**`grantedAgent`** · `pi-host/src/engine/roleDefinition.ts:130-142` · function · ×1 files · ×2 uses

```ts
export async function grantedAgent(
  setup: PlaceSetup,
  role: string,
  toolServer: ToolServer | undefined,
  factoryGrants: FactoryGrants,
): Promise<{ agent: AgentDefinition; grants: ToolGrant[] }>
```

`setup`'s definition with a fresh grant per server it lists, issued for `role`.

<a id="interface-PlaceSetup"></a>

**`PlaceSetup`** · `pi-host/src/engine/roleDefinition.ts:66` · type · ×0 files · ×0 uses

```ts
export type PlaceSetup
```

A place's agent definition without server grants, and the tools it lists on pi-host's and agent-factory's servers.

<a id="interface-expandedSkills"></a>

**`expandedSkills`** · `pi-host/src/engine/roleDefinition.ts:148-161` · function · ×0 files · ×0 uses

```ts
export async function expandedSkills(skills: readonly { name: string; path: string }[]): Promise<{ name: string; path: string }[]>
```

The skills with every listed skills folder (a folder without its own `SKILL.md`, as `~/.pi/agent/skills`)
replaced by the skills in it: Pi reads such a folder, but Claude takes only folders holding a `SKILL.md`.
