# `pi-host/src/engine/roleDefinition.ts`

Resolves a role thread's place through harness-bridge and completes its agent definition and tool grants.

`parseDeviations` accepts only `harness`, `model`, `thinking` (strings), `hide` ({tools?: string[]}) and `contextFiles` (absolute paths); any other key or shape is `invalid_input`. The checked deviations are spread whole into harness-bridge's `ThreadDeviations`, so `contextFiles` reach the definition at thread start and at the turn-start refresh alike.

Consumes:
- harness-bridge resolvePlace, piAgentDir, ThreadDeviations
- roles/<name>.role.md under ROLES_DIRECTORY
- pi-host's tool server (`../tools/host.ts`) for serverTools.gigachad
- agent-factory grants (`factoryGrants.ts`) for serverTools.factory

Provides:
- resolveThreadPlace(workspace, roleName, deviations, options)
- parseDeviations(value)
- placeSetup (definition without grants), grantedAgent (with grants)
- expandedSkills, ROLES_DIRECTORY, Deviations/ThreadConfig types

Invariants:
- DEVIATION_FIELDS = harness, model, thinking, hide, contextFiles; text fields harness/model/thinking; hide may hold only `tools` (isHiddenTools); contextFiles must be a list of absolute path strings (a `workspace:` entry is refused)
- The role file path is added to the deviations by pi-host (roleFilePath), never by the caller; role names match ^[a-z][a-z0-9-]*$
- Every file is read anew on every call; a PlaceError or RoleError becomes invalid_input
- Grants are issued last (factory first, then gigachad) so no earlier failure leaks one

## Directory

- [`pi-host/src/engine/`](../engine.md)

## Imports

- [`pi-host/src/engine/factoryGrants.ts`](factoryGrants.ts.md)
- [`pi-host/src/json.ts`](../json.ts.md)
- [`pi-host/src/tools/plugins.ts`](../tools/plugins.ts.md)

## Imported by

- [`pi-host/src/engine/index.ts`](index.ts.md)
- [`pi-host/src/engine/threadSetup.ts`](threadSetup.ts.md)
- [`pi-host/src/tools/backend.ts`](../tools/backend.ts.md)
- [`pi-host/src/tools/host.ts`](../tools/host.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlaceOptions`](#interface-PlaceOptions) | type | ×2 | ×2 | Where places are read from: role files in `rolesDirectory`; the global place file at `globalPlaceFile` (undefined:… | `pi-host/src/engine/roleDefinition.ts:74-78` |
| [`ROLES_DIRECTORY`](#interface-ROLES_DIRECTORY) | constant | ×2 | ×2 | The repository's `roles/` folder. | `pi-host/src/engine/roleDefinition.ts:47` |
| [`ThreadConfig`](#interface-ThreadConfig) | type | ×2 | ×4 | A thread's record in the backend: its role name and deviations. | `pi-host/src/engine/roleDefinition.ts:67` |
| [`parseDeviations`](#interface-parseDeviations) | function | ×2 | ×3 | `value` checked as deviations; absent is none. | `pi-host/src/engine/roleDefinition.ts:101-115` |
| [`placeSetup`](#interface-placeSetup) | function | ×2 | ×2 | The definition `place` stands for without grants, its server names checked against `toolServer`. | `pi-host/src/engine/roleDefinition.ts:154-166` |
| [`resolveThreadPlace`](#interface-resolveThreadPlace) | function | ×2 | ×3 | The place of a thread in `workspace` with role `roleName` and `deviations`. | `pi-host/src/engine/roleDefinition.ts:84-98` |
| [`Deviations`](#interface-Deviations) | type | ×1 | ×1 | A thread's deviations from its places (contract thread-config), stored by the backend with the thread's role. | `pi-host/src/engine/roleDefinition.ts:57-64` |
| [`grantedAgent`](#interface-grantedAgent) | function | ×1 | ×1 | `setup`'s definition with a fresh grant per server it lists, issued for `role`. | `pi-host/src/engine/roleDefinition.ts:169-181` |
| [`PlaceSetup`](#interface-PlaceSetup) | type | ×0 | ×0 | A place's agent definition without server grants, and the tools it lists on pi-host's and agent-factory's servers. | `pi-host/src/engine/roleDefinition.ts:81` |
| [`expandedSkills`](#interface-expandedSkills) | function | ×0 | ×0 | The skills with every listed skills folder (a folder without its own `SKILL.md`, as `~/.pi/agent/skills`) replaced by… | `pi-host/src/engine/roleDefinition.ts:187-200` |

<a id="interface-PlaceOptions"></a>

**`PlaceOptions`** · `pi-host/src/engine/roleDefinition.ts:74-78` · type · ×2 files · ×2 uses

```ts
export type PlaceOptions
```

Where places are read from: role files in `rolesDirectory`; the global place file at `globalPlaceFile`
(undefined: harness-bridge's default `~/.config/agents/place.md`; null: no global layer). `hasPlugins` tells whether
the workspace's project has a gigachad plugin (undefined: none has).

<a id="interface-ROLES_DIRECTORY"></a>

**`ROLES_DIRECTORY`** · `pi-host/src/engine/roleDefinition.ts:47` · constant · ×2 files · ×2 uses

```ts
export const ROLES_DIRECTORY
```

The repository's `roles/` folder.

<a id="interface-ThreadConfig"></a>

**`ThreadConfig`** · `pi-host/src/engine/roleDefinition.ts:67` · type · ×2 files · ×4 uses

```ts
export type ThreadConfig
```

A thread's record in the backend: its role name and deviations.

<a id="interface-parseDeviations"></a>

**`parseDeviations`** · `pi-host/src/engine/roleDefinition.ts:101-115` · function · ×2 files · ×3 uses

```ts
export function parseDeviations(value: unknown): Deviations
```

`value` checked as deviations; absent is none.

<a id="interface-placeSetup"></a>

**`placeSetup`** · `pi-host/src/engine/roleDefinition.ts:154-166` · function · ×2 files · ×2 uses

```ts
export async function placeSetup(place: ResolvedPlace, toolServer?: ToolServer): Promise<PlaceSetup>
```

The definition `place` stands for without grants, its server names checked against `toolServer`.

<a id="interface-resolveThreadPlace"></a>

**`resolveThreadPlace`** · `pi-host/src/engine/roleDefinition.ts:84-98` · function · ×2 files · ×3 uses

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

**`Deviations`** · `pi-host/src/engine/roleDefinition.ts:57-64` · type · ×1 files · ×1 uses

```ts
export type Deviations
```

A thread's deviations from its places (contract thread-config), stored by the backend with the thread's role.

<a id="interface-grantedAgent"></a>

**`grantedAgent`** · `pi-host/src/engine/roleDefinition.ts:169-181` · function · ×1 files · ×1 uses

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

**`PlaceSetup`** · `pi-host/src/engine/roleDefinition.ts:81` · type · ×0 files · ×0 uses

```ts
export type PlaceSetup
```

A place's agent definition without server grants, and the tools it lists on pi-host's and agent-factory's servers.

<a id="interface-expandedSkills"></a>

**`expandedSkills`** · `pi-host/src/engine/roleDefinition.ts:187-200` · function · ×0 files · ×0 uses

```ts
export async function expandedSkills(skills: readonly { name: string; path: string }[]): Promise<{ name: string; path: string }[]>
```

The skills with every listed skills folder (a folder without its own `SKILL.md`, as `~/.pi/agent/skills`)
replaced by the skills in it: Pi reads such a folder, but Claude takes only folders holding a `SKILL.md`.
