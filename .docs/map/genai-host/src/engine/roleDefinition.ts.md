# `genai-host/src/engine/roleDefinition.ts`

Works out the full setup of an agent thread from its role, its agent, user and project settings and its own changes.

A thread is started with little more than a role name and maybe an agent. What it really runs on comes from several layered files; the merged result is called the thread's place, resolved for a new thread and again before later turns.

Consumes:
- harness-bridge's place resolution over the global place file, the role file, the project's place file and the agent
- harness-bridge's completion of the Pi extras: extension paths and files copied from the user's Pi agent folder
- Role files in the repository's roles folder
- Whether the workspace's project has a plugin, asked by the caller's function

Provides:
- A resolved place with a version that tells whether a thread's setup changed
- The thread's definition without tool access, and the same with fresh grants
- Checked thread deviations: harness, model, thinking, hidden tools and extra context files

Invariants:
- The version covers the place and role files, the agent and its prompts, the deviations, whether plugins exist, copied agent folder files and expanded skill paths (in any order), but not the content of skills, context files or extensions
- All files are read anew on every call
- `grantedAgent` issues grants last, so that an earlier failure leaks none, and the factory grant first, because its command line call may fail; the caller must bind or revoke them
- A coding thread gets pi-context-prune and its settings from the role itself (roles/thread.role.md), never from the user's global place file; test/codingContextPrune.test.ts checks it

Facts:
- An unknown agent is `not_found`; a broken or unreadable agent, like a missing role file, is `invalid_input`
- A role name must match a strict pattern before it becomes a file path
- A place may name only the running tool server and `factory` as tool servers
- Plugin tools are left out unless the project has a plugin; with one the version gets a suffix, so running threads pick them up at their next turn
- A plugin lookup that rejects makes the resolution reject: whether that counts as no plugins is the caller's choice

## Directory

- [`genai-host/src/engine/`](../engine.md)

## Imports

- [`genai-host/src/engine/agents.ts`](agents.ts.md)
- [`genai-host/src/engine/factoryGrants.ts`](factoryGrants.ts.md)
- [`genai-host/src/json.ts`](../json.ts.md)
- [`genai-host/src/tools/plugins.ts`](../tools/plugins.ts.md)
- [`genai-host/src/tools/subagents.ts`](../tools/subagents.ts.md)

## Imported by

- [`genai-host/src/engine/index.ts`](index.ts.md)
- [`genai-host/src/engine/threadSetup.ts`](threadSetup.ts.md)
- [`genai-host/src/tools/findings.ts`](../tools/findings.ts.md)
- [`genai-host/src/tools/host.ts`](../tools/host.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ROLES_DIRECTORY`](#interface-ROLES_DIRECTORY) | constant | ×3 | ×3 |  | `genai-host/src/engine/roleDefinition.ts:26` |
| [`placeSetup`](#interface-placeSetup) | function | ×3 | ×3 | Rejects when `place` names a tool server other than `toolServer` or agent-factory's. | `genai-host/src/engine/roleDefinition.ts:138-152` |
| [`resolveThreadPlace`](#interface-resolveThreadPlace) | function | ×3 | ×3 | Rejects also when `options.hasPlugins` does. | `genai-host/src/engine/roleDefinition.ts:61-78` |
| [`PlaceOptions`](#interface-PlaceOptions) | type | ×2 | ×2 | `globalPlaceFile`: undefined reads `~/.config/agents/place.md`, null no global file. `hasPlugins`: whether the… | `genai-host/src/engine/roleDefinition.ts:51-55` |
| [`parseDeviations`](#interface-parseDeviations) | function | ×2 | ×2 |  | `genai-host/src/engine/roleDefinition.ts:80-94` |
| [`Deviations`](#interface-Deviations) | type | ×1 | ×1 | What one thread changes about its role and places. | `genai-host/src/engine/roleDefinition.ts:36-43` |
| [`ThreadConfig`](#interface-ThreadConfig) | type | ×1 | ×4 |  | `genai-host/src/engine/roleDefinition.ts:45` |
| [`grantedAgent`](#interface-grantedAgent) | function | ×1 | ×1 | `setup`'s definition with a fresh grant per server it lists, issued for `role`. | `genai-host/src/engine/roleDefinition.ts:155-167` |
| [`PlaceSetup`](#interface-PlaceSetup) | type | ×0 | ×0 | An agent definition still without tool server grants, and the tools each server is to be granted. | `genai-host/src/engine/roleDefinition.ts:58` |
| [`expandedSkills`](#interface-expandedSkills) | function | ×0 | ×0 | Replaces each skills folder by its skills: Claude takes only folders that hold a `SKILL.md`. | `genai-host/src/engine/roleDefinition.ts:170-183` |

<a id="interface-ROLES_DIRECTORY"></a>

**`ROLES_DIRECTORY`** · `genai-host/src/engine/roleDefinition.ts:26` · constant · ×3 files · ×3 uses

```ts
export const ROLES_DIRECTORY
```

<a id="interface-placeSetup"></a>

**`placeSetup`** · `genai-host/src/engine/roleDefinition.ts:138-152` · function · ×3 files · ×3 uses

```ts
export async function placeSetup(place: ResolvedPlace, toolServer?: ToolServer): Promise<PlaceSetup>
```

Rejects when `place` names a tool server other than `toolServer` or agent-factory's.

<a id="interface-resolveThreadPlace"></a>

**`resolveThreadPlace`** · `genai-host/src/engine/roleDefinition.ts:61-78` · function · ×3 files · ×3 uses

```ts
export async function resolveThreadPlace(
  workspace: string,
  roleName: unknown,
  deviations: Deviations,
  options: PlaceOptions,
  agent?: ResolveOptions["agent"],
): Promise<ResolvedPlace>
```

Rejects also when `options.hasPlugins` does.

<a id="interface-PlaceOptions"></a>

**`PlaceOptions`** · `genai-host/src/engine/roleDefinition.ts:51-55` · type · ×2 files · ×2 uses

```ts
export type PlaceOptions
```

`globalPlaceFile`: undefined reads `~/.config/agents/place.md`, null no global file.
`hasPlugins`: whether the workspace's project has a gigachad plugin; left out, none has.

<a id="interface-parseDeviations"></a>

**`parseDeviations`** · `genai-host/src/engine/roleDefinition.ts:80-94` · function · ×2 files · ×2 uses

```ts
export function parseDeviations(value: unknown): Deviations
```

<a id="interface-Deviations"></a>

**`Deviations`** · `genai-host/src/engine/roleDefinition.ts:36-43` · type · ×1 files · ×1 uses

```ts
export type Deviations
```

What one thread changes about its role and places.

<a id="interface-ThreadConfig"></a>

**`ThreadConfig`** · `genai-host/src/engine/roleDefinition.ts:45` · type · ×1 files · ×4 uses

```ts
export type ThreadConfig
```

<a id="interface-grantedAgent"></a>

**`grantedAgent`** · `genai-host/src/engine/roleDefinition.ts:155-167` · function · ×1 files · ×1 uses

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

**`PlaceSetup`** · `genai-host/src/engine/roleDefinition.ts:58` · type · ×0 files · ×0 uses

```ts
export type PlaceSetup
```

An agent definition still without tool server grants, and the tools each server is to be granted.

<a id="interface-expandedSkills"></a>

**`expandedSkills`** · `genai-host/src/engine/roleDefinition.ts:170-183` · function · ×0 files · ×0 uses

```ts
export async function expandedSkills(skills: readonly { name: string; path: string }[]): Promise<{ name: string; path: string }[]>
```

Replaces each skills folder by its skills: Claude takes only folders that hold a `SKILL.md`.
