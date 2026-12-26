# `genai-host/src/engine/roleDefinition.ts`

Works out the full setup of an agent thread from its role, its agent, user and project settings and its own changes.

A thread is started with little more than a role name and, if one was chosen, an agent. What it really runs on (model, instructions, skills, extensions, tools) comes from several files that are layered on each other; the merged result is called the thread's place. This file resolves it for a new thread and again before later turns, and completes it with what the engine expects.

Consumes:
- harness-bridge's place resolution over the user's global place file, the role file, the project's place file and the agent of the registry it is given
- harness-bridge's completion of the Pi extras: absolute extension paths and the files copied from the user's Pi agent directory
- Role files in the repository's roles folder, picked by name
- The backend's answer whether a project has a plugin

Provides:
- A resolved place with a version that changes with the text of the place and role files, the agent and the prompts it names, the thread's deviations, whether plugin tools apply, the copied agent directory files (path and content) and the paths of the expanded skills
- The thread's definition without tool access, and the same with fresh grants
- Checked thread deviations: harness, model, thinking, hidden tools and extra context files

Invariants:
- All files are read anew on every call, so an edit applies to the next resolution without a restart; an existing thread takes it over only when the version changed too
- Copied files and skill paths are sorted before they enter the version, so the order a folder lists them in does not change it
- A role name must match a strict pattern before it becomes a file path
- A place may name only the running tool server and `factory` as tool servers
- Grants are issued last, the factory's first because its call may fail, so an earlier error leaks none; the caller binds or revokes them

Facts:
- An unknown agent is `not_found`; a missing role file and a broken agent are `invalid_input`
- The content of skills, context files other than an agent's prompts, and extensions is not part of the version
- Plugin tools are left out unless the project has a plugin; with one the version gets a suffix, so running threads pick them up at their next turn
- A failed plugin lookup counts as no plugin, so that a silent backend does not block thread starts
- A listed folder of skills is replaced by the skills in it, because Claude accepts only folders with a SKILL.md
- A file to copy that cannot be read, other than a missing one, fails the resolution, at a thread's start and at its refresh

## Directory

- [`genai-host/src/engine/`](../engine.md)

## Imports

- [`genai-host/src/engine/agents.ts`](agents.ts.md)
- [`genai-host/src/engine/factoryGrants.ts`](factoryGrants.ts.md)
- [`genai-host/src/json.ts`](../json.ts.md)
- [`genai-host/src/tools/plugins.ts`](../tools/plugins.ts.md)

## Imported by

- [`genai-host/src/engine/index.ts`](index.ts.md)
- [`genai-host/src/engine/threadSetup.ts`](threadSetup.ts.md)
- [`genai-host/src/tools/findings.ts`](../tools/findings.ts.md)
- [`genai-host/src/tools/host.ts`](../tools/host.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ROLES_DIRECTORY`](#interface-ROLES_DIRECTORY) | constant | ×3 | ×3 | The repository's `roles/` folder. | `genai-host/src/engine/roleDefinition.ts:51` |
| [`PlaceOptions`](#interface-PlaceOptions) | type | ×2 | ×2 | Where places are read from: role files in `rolesDirectory`; the global place file at `globalPlaceFile` (undefined:… | `genai-host/src/engine/roleDefinition.ts:77-81` |
| [`parseDeviations`](#interface-parseDeviations) | function | ×2 | ×2 | `value` checked as deviations; absent is none. | `genai-host/src/engine/roleDefinition.ts:107-121` |
| [`placeSetup`](#interface-placeSetup) | function | ×2 | ×2 | The definition `place` stands for without grants, its server names checked against `toolServer`. | `genai-host/src/engine/roleDefinition.ts:170-180` |
| [`resolveThreadPlace`](#interface-resolveThreadPlace) | function | ×2 | ×2 | The place of a thread in `workspace` with role `roleName`, `deviations` and, when given, `agent` on top of the role. | `genai-host/src/engine/roleDefinition.ts:87-104` |
| [`Deviations`](#interface-Deviations) | type | ×1 | ×1 | A thread's deviations from its places (contract thread-config), stored by the backend with the thread's role. | `genai-host/src/engine/roleDefinition.ts:60-67` |
| [`ThreadConfig`](#interface-ThreadConfig) | type | ×1 | ×4 | A thread's record in the backend: its role name, deviations and agent; an absent agent is none. | `genai-host/src/engine/roleDefinition.ts:70` |
| [`grantedAgent`](#interface-grantedAgent) | function | ×1 | ×1 | `setup`'s definition with a fresh grant per server it lists, issued for `role`. | `genai-host/src/engine/roleDefinition.ts:183-195` |
| [`PlaceSetup`](#interface-PlaceSetup) | type | ×0 | ×0 | A place's agent definition without server grants, and the tools it lists on genai-host's and agent-factory's servers. | `genai-host/src/engine/roleDefinition.ts:84` |
| [`expandedSkills`](#interface-expandedSkills) | function | ×0 | ×0 | The skills with every listed skills folder (a folder without its own `SKILL.md`, as `~/.pi/agent/skills`) replaced by… | `genai-host/src/engine/roleDefinition.ts:201-214` |

<a id="interface-ROLES_DIRECTORY"></a>

**`ROLES_DIRECTORY`** · `genai-host/src/engine/roleDefinition.ts:51` · constant · ×3 files · ×3 uses

```ts
export const ROLES_DIRECTORY
```

The repository's `roles/` folder.

<a id="interface-PlaceOptions"></a>

**`PlaceOptions`** · `genai-host/src/engine/roleDefinition.ts:77-81` · type · ×2 files · ×2 uses

```ts
export type PlaceOptions
```

Where places are read from: role files in `rolesDirectory`; the global place file at `globalPlaceFile`
(undefined: harness-bridge's default `~/.config/agents/place.md`; null: no global layer). `hasPlugins` tells whether
the workspace's project has a gigachad plugin (undefined: none has).

<a id="interface-parseDeviations"></a>

**`parseDeviations`** · `genai-host/src/engine/roleDefinition.ts:107-121` · function · ×2 files · ×2 uses

```ts
export function parseDeviations(value: unknown): Deviations
```

`value` checked as deviations; absent is none.

<a id="interface-placeSetup"></a>

**`placeSetup`** · `genai-host/src/engine/roleDefinition.ts:170-180` · function · ×2 files · ×2 uses

```ts
export async function placeSetup(place: ResolvedPlace, toolServer?: ToolServer): Promise<PlaceSetup>
```

The definition `place` stands for without grants, its server names checked against `toolServer`.

<a id="interface-resolveThreadPlace"></a>

**`resolveThreadPlace`** · `genai-host/src/engine/roleDefinition.ts:87-104` · function · ×2 files · ×2 uses

```ts
export async function resolveThreadPlace(
  workspace: string,
  roleName: unknown,
  deviations: Deviations,
  options: PlaceOptions,
  agent?: ResolveOptions["agent"],
): Promise<ResolvedPlace>
```

The place of a thread in `workspace` with role `roleName`, `deviations` and, when given, `agent` on top of the role.

<a id="interface-Deviations"></a>

**`Deviations`** · `genai-host/src/engine/roleDefinition.ts:60-67` · type · ×1 files · ×1 uses

```ts
export type Deviations
```

A thread's deviations from its places (contract thread-config), stored by the backend with the thread's role.

<a id="interface-ThreadConfig"></a>

**`ThreadConfig`** · `genai-host/src/engine/roleDefinition.ts:70` · type · ×1 files · ×4 uses

```ts
export type ThreadConfig
```

A thread's record in the backend: its role name, deviations and agent; an absent agent is none.

<a id="interface-grantedAgent"></a>

**`grantedAgent`** · `genai-host/src/engine/roleDefinition.ts:183-195` · function · ×1 files · ×1 uses

```ts
export async function grantedAgent(
  setup: PlaceSetup,
  role: string,
  toolServer: ToolServer | undefined,
  factoryGrants: FactoryGrants,
): Promise<{ agent: AgentDefinition; grants: ThreadGrant[] }>
```

`setup`'s definition with a fresh grant per server it lists, issued for `role`.

<a id="interface-PlaceSetup"></a>

**`PlaceSetup`** · `genai-host/src/engine/roleDefinition.ts:84` · type · ×0 files · ×0 uses

```ts
export type PlaceSetup
```

A place's agent definition without server grants, and the tools it lists on genai-host's and agent-factory's servers.

<a id="interface-expandedSkills"></a>

**`expandedSkills`** · `genai-host/src/engine/roleDefinition.ts:201-214` · function · ×0 files · ×0 uses

```ts
export async function expandedSkills(skills: readonly { name: string; path: string }[]): Promise<{ name: string; path: string }[]>
```

The skills with every listed skills folder (a folder without its own `SKILL.md`, as `~/.pi/agent/skills`)
replaced by the skills in it: Pi reads such a folder, but Claude takes only folders holding a `SKILL.md`.
