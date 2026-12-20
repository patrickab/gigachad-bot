# `pi-host/src/engine/roleDefinition.ts`

Builds `createSession`'s input from a named role file (contract role-files): its agent definition and, without a…

## Directory

- [`pi-host/src/engine/`](../engine.md)

## Imports

- [`pi-host/src/engine/factoryGrants.ts`](factoryGrants.ts.md)
- [`pi-host/src/json.ts`](../json.ts.md)

## Imported by

- [`pi-host/src/engine/index.ts`](index.ts.md)
- [`pi-host/src/tools/host.ts`](../tools/host.ts.md)

## Interfaces

| Name | Kind | Imported by (files) | Uses | Description | Location |
| --- | --- | --- | --- | --- | --- |
| [`ROLES_DIRECTORY`](#interface-ROLES_DIRECTORY) | constant | ×2 | ×2 | The repository's `roles/` folder. | `pi-host/src/engine/roleDefinition.ts:36` |
| [`RoleSession`](#interface-RoleSession) | type | ×1 | ×1 | `createSession`'s input and the tool grants its agent definition holds. | `pi-host/src/engine/roleDefinition.ts:49` |
| [`roleSession`](#interface-roleSession) | function | ×1 | ×2 | `createSession`'s input (without `role`) for role `roleName`: `agent` added, the role's defaults without a harness, its… | `pi-host/src/engine/roleDefinition.ts:55-72` |
| [`expandedSkills`](#interface-expandedSkills) | function | ×0 | ×0 | The role's skills with every listed skills folder (a folder without its own `SKILL.md`, as `~/.pi/agent/skills`)… | `pi-host/src/engine/roleDefinition.ts:112-125` |

<a id="interface-ROLES_DIRECTORY"></a>

**`ROLES_DIRECTORY`** · `pi-host/src/engine/roleDefinition.ts:36` · constant · ×2 files · ×2 uses

```ts
export const ROLES_DIRECTORY
```

The repository's `roles/` folder.

<a id="interface-RoleSession"></a>

**`RoleSession`** · `pi-host/src/engine/roleDefinition.ts:49` · type · ×1 files · ×1 uses

```ts
export type RoleSession
```

`createSession`'s input and the tool grants its agent definition holds.

<a id="interface-roleSession"></a>

**`roleSession`** · `pi-host/src/engine/roleDefinition.ts:55-72` · function · ×1 files · ×2 uses

```ts
export async function roleSession(
  roleName: unknown,
  request: Record<string, unknown>,
  rolesDirectory: string,
  toolServer?: ToolServer,
  factoryGrants: FactoryGrants = createFactoryGrants(),
): Promise<RoleSession>
```

`createSession`'s input (without `role`) for role `roleName`: `agent` added, the role's defaults without a harness,
its server tools from `toolServer` and `factoryGrants`.

<a id="interface-expandedSkills"></a>

**`expandedSkills`** · `pi-host/src/engine/roleDefinition.ts:112-125` · function · ×0 files · ×0 uses

```ts
export async function expandedSkills(skills: readonly { name: string; path: string }[]): Promise<{ name: string; path: string }[]>
```

The role's skills with every listed skills folder (a folder without its own `SKILL.md`, as `~/.pi/agent/skills`)
replaced by the skills in it: Pi reads such a folder, but Claude takes only folders holding a `SKILL.md`.
