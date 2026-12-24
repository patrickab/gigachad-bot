# `genai-host/src/engine/roleDefinition.ts`

A role thread's place (contract thread-config, contract places): resolved by harness-bridge's `resolvePlace` from the…

## Directory

- [`genai-host/src/engine/`](../engine.md)

## Imports

- [`genai-host/src/engine/factoryGrants.ts`](factoryGrants.ts.md)
- [`genai-host/src/json.ts`](../json.ts.md)
- [`genai-host/src/tools/plugins.ts`](../tools/plugins.ts.md)

## Imported by

- [`genai-host/src/engine/index.ts`](index.ts.md)
- [`genai-host/src/engine/threadSetup.ts`](threadSetup.ts.md)
- [`genai-host/src/tools/backend.ts`](../tools/backend.ts.md)
- [`genai-host/src/tools/host.ts`](../tools/host.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`PlaceOptions`](#interface-PlaceOptions) | type | ×2 | ×2 | Where places are read from: role files in `rolesDirectory`; the global place file at `globalPlaceFile` (undefined:… | `genai-host/src/engine/roleDefinition.ts:74-78` |
| [`ROLES_DIRECTORY`](#interface-ROLES_DIRECTORY) | constant | ×2 | ×2 | The repository's `roles/` folder. | `genai-host/src/engine/roleDefinition.ts:47` |
| [`ThreadConfig`](#interface-ThreadConfig) | type | ×2 | ×4 | A thread's record in the backend: its role name and deviations. | `genai-host/src/engine/roleDefinition.ts:67` |
| [`parseDeviations`](#interface-parseDeviations) | function | ×2 | ×3 | `value` checked as deviations; absent is none. | `genai-host/src/engine/roleDefinition.ts:101-115` |
| [`placeSetup`](#interface-placeSetup) | function | ×2 | ×2 | The definition `place` stands for without grants, its server names checked against `toolServer`. | `genai-host/src/engine/roleDefinition.ts:154-166` |
| [`resolveThreadPlace`](#interface-resolveThreadPlace) | function | ×2 | ×3 | The place of a thread in `workspace` with role `roleName` and `deviations`. | `genai-host/src/engine/roleDefinition.ts:84-98` |
| [`Deviations`](#interface-Deviations) | type | ×1 | ×1 | A thread's deviations from its places (contract thread-config), stored by the backend with the thread's role. | `genai-host/src/engine/roleDefinition.ts:57-64` |
| [`grantedAgent`](#interface-grantedAgent) | function | ×1 | ×1 | `setup`'s definition with a fresh grant per server it lists, issued for `role`. | `genai-host/src/engine/roleDefinition.ts:169-181` |
| [`PlaceSetup`](#interface-PlaceSetup) | type | ×0 | ×0 | A place's agent definition without server grants, and the tools it lists on genai-host's and agent-factory's servers. | `genai-host/src/engine/roleDefinition.ts:81` |
| [`expandedSkills`](#interface-expandedSkills) | function | ×0 | ×0 | The skills with every listed skills folder (a folder without its own `SKILL.md`, as `~/.pi/agent/skills`) replaced by… | `genai-host/src/engine/roleDefinition.ts:187-200` |

<a id="interface-PlaceOptions"></a>

**`PlaceOptions`** · `genai-host/src/engine/roleDefinition.ts:74-78` · type · ×2 files · ×2 uses

```ts
export type PlaceOptions
```

Where places are read from: role files in `rolesDirectory`; the global place file at `globalPlaceFile`
(undefined: harness-bridge's default `~/.config/agents/place.md`; null: no global layer). `hasPlugins` tells whether
the workspace's project has a gigachad plugin (undefined: none has).

<a id="interface-ROLES_DIRECTORY"></a>

**`ROLES_DIRECTORY`** · `genai-host/src/engine/roleDefinition.ts:47` · constant · ×2 files · ×2 uses

```ts
export const ROLES_DIRECTORY
```

The repository's `roles/` folder.

<a id="interface-ThreadConfig"></a>

**`ThreadConfig`** · `genai-host/src/engine/roleDefinition.ts:67` · type · ×2 files · ×4 uses

```ts
export type ThreadConfig
```

A thread's record in the backend: its role name and deviations.

<a id="interface-parseDeviations"></a>

**`parseDeviations`** · `genai-host/src/engine/roleDefinition.ts:101-115` · function · ×2 files · ×3 uses

```ts
export function parseDeviations(value: unknown): Deviations
```

`value` checked as deviations; absent is none.

<a id="interface-placeSetup"></a>

**`placeSetup`** · `genai-host/src/engine/roleDefinition.ts:154-166` · function · ×2 files · ×2 uses

```ts
export async function placeSetup(place: ResolvedPlace, toolServer?: ToolServer): Promise<PlaceSetup>
```

The definition `place` stands for without grants, its server names checked against `toolServer`.

<a id="interface-resolveThreadPlace"></a>

**`resolveThreadPlace`** · `genai-host/src/engine/roleDefinition.ts:84-98` · function · ×2 files · ×3 uses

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

**`Deviations`** · `genai-host/src/engine/roleDefinition.ts:57-64` · type · ×1 files · ×1 uses

```ts
export type Deviations
```

A thread's deviations from its places (contract thread-config), stored by the backend with the thread's role.

<a id="interface-grantedAgent"></a>

**`grantedAgent`** · `genai-host/src/engine/roleDefinition.ts:169-181` · function · ×1 files · ×1 uses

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

**`PlaceSetup`** · `genai-host/src/engine/roleDefinition.ts:81` · type · ×0 files · ×0 uses

```ts
export type PlaceSetup
```

A place's agent definition without server grants, and the tools it lists on genai-host's and agent-factory's servers.

<a id="interface-expandedSkills"></a>

**`expandedSkills`** · `genai-host/src/engine/roleDefinition.ts:187-200` · function · ×0 files · ×0 uses

```ts
export async function expandedSkills(skills: readonly { name: string; path: string }[]): Promise<{ name: string; path: string }[]>
```

The skills with every listed skills folder (a folder without its own `SKILL.md`, as `~/.pi/agent/skills`)
replaced by the skills in it: Pi reads such a folder, but Claude takes only folders holding a `SKILL.md`.
